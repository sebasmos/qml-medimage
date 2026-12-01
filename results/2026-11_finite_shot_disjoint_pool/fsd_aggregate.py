#!/usr/bin/env python3
"""fsd_aggregate.py -- results/2026-11_finite_shot_disjoint_pool:
Aggregates parts/*.csv (never smoke/) across 216 units (12 cells x 18 disjoint subsets)
with subset-level 90% bootstrap CIs (R_BOOT=2000), exact 2^18 sign-flip tests, and Holm.
Strict DUA: aggregates only, zero em/en dashes.
"""

import argparse
import glob
import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)

_spec_fs_agg = importlib.util.spec_from_file_location('fs_agg_stored', os.path.join(RES, '2026-11_finite_shot', 'fs_aggregate.py'))
fa = importlib.util.module_from_spec(_spec_fs_agg)
_spec_fs_agg.loader.exec_module(fa)

_spec_bh = importlib.util.spec_from_file_location('bh_analyze', os.path.join(RES, '2026-11_bands_holm', 'analyze.py'))
BH = importlib.util.module_from_spec(_spec_bh)
_spec_bh.loader.exec_module(BH)

FTO_DIR = os.path.join(RES, '2026-11_finite_shot_train_only')

ENCODERS = ['rad-dino', 'medsiglip-v2']
CELLS = [(4, '1'), (8, '1'), (12, '1'), (16, '1'), (64, '1'), (64, '1/sqrt(q/16)')]
K_SUBSETS = 18
N_UNITS = len(ENCODERS) * len(CELLS) * K_SUBSETS  # 216
SHOTS = [64, 256, 1024, 4096, 16384]
EXT_SHOTS = fa.EXT_SHOTS
MARGIN = 0.02
R_BOOT = 2000
METRICS = ['test_f1', 'test_auc']
CELL_COLS = ['model', 'q', 'beta_name']


def boot_ci90(diff_vec, rng_seed=0):
    rng = np.random.RandomState(rng_seed)
    n = len(diff_vec)
    idx = rng.randint(0, n, size=(R_BOOT, n))
    means = diff_vec[idx].mean(axis=1)
    lo, hi = np.percentile(means, [5.0, 95.0])
    return float(lo), float(hi)


def paired_18(a_vec, b_vec, one_sided=False):
    a = np.asarray(a_vec, dtype=float)
    b = np.asarray(b_vec, dtype=float)
    d = a - b
    n = len(d)
    assert n == K_SUBSETS, f'expected {K_SUBSETS} subsets, got {n}'
    dm = float(d.mean())
    sd = float(d.std(ddof=1))
    se = sd / np.sqrt(n)
    t_crit = float(stats.t.ppf(0.95, df=n - 1))
    t_lo, t_hi = dm - t_crit * se, dm + t_crit * se
    b_lo, b_hi = boot_ci90(d, rng_seed=0)
    p_two = float(BH.signflip_two(d))
    if one_sided:
        # Exact one-sided P(signflip mean >= dm)
        p_val = p_two * 0.5 if dm > 0 else (1.0 - 0.5 * p_two if dm < 0 else 1.0)
    else:
        p_val = p_two
    return {
        'n_subsets': n,
        'a_mean': float(a.mean()),
        'b_mean': float(b.mean()),
        'delta_mean': dm,
        'delta_sd': sd,
        'boot90_low': b_lo,
        'boot90_high': b_hi,
        't90_low': float(t_lo),
        't90_high': float(t_hi),
        'p_signflip': float(p_val),
        'wins': int((d > 0).sum()),
        'losses': int((d < 0).sum()),
        'ties': int((d == 0).sum()),
    }


def check_clean(text, label):
    assert '\u2014' not in text and '\u2013' not in text, f'Dash check failed in {label}'


def main(parts_dir, out_dir):
    s_files = sorted(glob.glob(os.path.join(parts_dir, 'S_*.csv')))
    k_files = sorted(glob.glob(os.path.join(parts_dir, 'K_*.csv')))
    r_files = sorted(glob.glob(os.path.join(parts_dir, 'R_*.csv')))
    if len(s_files) != N_UNITS or len(k_files) != N_UNITS or len(r_files) != N_UNITS:
        sys.exit(f'incomplete parts in {parts_dir}: S={len(s_files)} K={len(k_files)} R={len(r_files)} (expected {N_UNITS})')

    rep = pd.concat([pd.read_csv(f, dtype={'beta_name': str}) for f in s_files], ignore_index=True)
    rep = rep.sort_values(CELL_COLS + ['seed', 'arm', 'shots', 'rep']).reset_index(drop=True)
    rep.to_csv(os.path.join(out_dir, 'all_replicates.csv'), index=False, float_format='%.8g')

    kst = pd.concat([pd.read_csv(f, dtype={'beta_name': str}) for f in k_files], ignore_index=True)
    kst = kst.sort_values(CELL_COLS + ['seed']).reset_index(drop=True)
    kst.to_csv(os.path.join(out_dir, 'kernel_shots_per_seed.csv'), index=False, float_format='%.8g')

    units = pd.concat([pd.read_csv(f, dtype={'beta_name': str}) for f in r_files], ignore_index=True)
    units = units.sort_values(CELL_COLS + ['subset']).reset_index(drop=True)
    units.to_csv(os.path.join(out_dir, 'units.csv'), index=False, float_format='%.8g')

    num_cols = ['test_f1', 'test_auc', 'test_precision', 'test_recall', 'collapse', 'n_sv', 'train_f1',
                'frac_zero_offdiag', 'frac_blind_test_rows', 'min_eig', 'n_neg_eig', 'rel_err_offdiag', 'conv_warn']
    g = rep.groupby(CELL_COLS + ['arm', 'shots', 'seed'])
    ps = g[num_cols].mean().reset_index()
    ps['n_rep'] = g.size().to_numpy()
    ps['mc_sd_f1'] = g['test_f1'].std(ddof=1).to_numpy()
    ps['mc_sd_auc'] = g['test_auc'].std(ddof=1).to_numpy()
    ps['level'] = [fa.level_name(a, s) for a, s in zip(ps.arm, ps.shots)]
    ps.to_csv(os.path.join(out_dir, 'per_seed.csv'), index=False, float_format='%.8g')

    gc = ps.groupby(CELL_COLS + ['arm', 'shots', 'level'])
    cell = gc.agg(
        n_subsets=('seed', 'count'),
        f1_mean=('test_f1', 'mean'),
        f1_sd_subsets=('test_f1', lambda s: s.std(ddof=1)),
        auc_mean=('test_auc', 'mean'),
        auc_sd_subsets=('test_auc', lambda s: s.std(ddof=1)),
        mc_sd_f1_mean=('mc_sd_f1', 'mean'),
        mc_sd_auc_mean=('mc_sd_auc', 'mean'),
        collapse_frac=('collapse', 'mean'),
        n_sv_mean=('n_sv', 'mean'),
        train_f1_mean=('train_f1', 'mean'),
        frac_zero_offdiag=('frac_zero_offdiag', 'mean'),
        frac_blind_test_rows=('frac_blind_test_rows', 'mean'),
        min_eig_mean=('min_eig', 'mean'),
        n_neg_eig_mean=('n_neg_eig', 'mean'),
        rel_err_offdiag=('rel_err_offdiag', 'mean'),
        conv_warn_frac=('conv_warn', 'mean'),
        n_rep_min=('n_rep', 'min'),
    ).reset_index()
    cell.to_csv(os.path.join(out_dir, 'cell_summary.csv'), index=False, float_format='%.8g')

    def vec_of(model, q, bname, arm, shots, metric):
        d = ps[(ps.model == model) & (ps.q == q) & (ps.beta_name == bname) & (ps.arm == arm) & (ps.shots == shots)]
        return d.set_index('seed')[metric].sort_index()

    cells = [(m, q, b) for m in ENCODERS for (q, b) in CELLS]
    con = []
    for metric in METRICS:
        for (m, q, b) in cells:
            ex = vec_of(m, q, b, 'q_exact', 0, metric)
            rbf = vec_of(m, q, b, 'rbf_cv', 0, metric)
            base = {'metric': metric, 'model': m, 'q': q, 'beta_name': b}
            con.append({
                **base, 'contrast': 'q_minus_rbfcv', 'level': 'exact', 'mode': 'exact', 'shots': 0,
                'family': f'q_minus_rbfcv|{metric}|exact', **paired_18(ex.values, rbf.values),
            })
            for mode in ['psd', 'raw']:
                for S in SHOTS:
                    sm = vec_of(m, q, b, f'q_shots_{mode}', S, metric)
                    con.append({
                        **base, 'contrast': 'shots_minus_exact', 'level': f'{mode}_{S}', 'mode': mode, 'shots': S,
                        'family': f'shots_minus_exact|{metric}|{mode}_{S}', **paired_18(sm.values, ex.values),
                    })
                    con.append({
                        **base, 'contrast': 'q_minus_rbfcv', 'level': f'{mode}_{S}', 'mode': mode, 'shots': S,
                        'family': f'q_minus_rbfcv|{metric}|{mode}_{S}', **paired_18(sm.values, rbf.values),
                    })
                    if metric == 'test_auc':
                        half = np.full(K_SUBSETS, 0.5)
                        con.append({
                            **base, 'contrast': 'auc_minus_half', 'level': f'{mode}_{S}', 'mode': mode, 'shots': S,
                            'family': f'auc_minus_half|q{q}|{mode}', **paired_18(sm.values, half, one_sided=True),
                        })
    con = pd.DataFrame(con)
    con['p_holm'] = np.nan
    con['family_size'] = 0
    for fam, gi in con.groupby('family').groups.items():
        con.loc[gi, 'p_holm'] = fa.holm(con.loc[gi, 'p_signflip'].to_numpy())
        con.loc[gi, 'family_size'] = len(gi)
    con['within_margin_boot90'] = (con.boot90_low >= -MARGIN) & (con.boot90_high <= MARGIN)
    con['within_margin_t90'] = (con.t90_low >= -MARGIN) & (con.t90_high <= MARGIN)
    con['verdict_holm'] = np.where(con.p_holm < 0.05, np.where(con.delta_mean > 0, 'ahead', 'behind'), 'no detectable difference')
    con.to_csv(os.path.join(out_dir, 'contrasts.csv'), index=False, float_format='%.8g')

    # R1 shot tolerance
    r1 = []
    for metric in METRICS:
        for mode in ['psd', 'raw']:
            for (m, q, b) in cells:
                d = con[(con.contrast == 'shots_minus_exact') & (con.metric == metric) & (con['mode'] == mode) &
                        (con.model == m) & (con.q == q) & (con.beta_name == b)].set_index('shots')
                ok_boot = [bool(d.loc[S, 'within_margin_boot90']) for S in SHOTS]
                ok_t = [bool(d.loc[S, 'within_margin_t90']) for S in SHOTS]
                stol_b = next((S for i, S in enumerate(SHOTS) if all(ok_boot[i:])), None)
                stol_t = next((S for i, S in enumerate(SHOTS) if all(ok_t[i:])), None)
                r1.append({
                    'metric': metric, 'mode': mode, 'model': m, 'q': q, 'beta_name': b,
                    'S_tol_boot90': str(stol_b) if stol_b else '>16384',
                    'S_tol_t90': str(stol_t) if stol_t else '>16384',
                    'n_subsets': K_SUBSETS,
                    **{f'delta_{S}': d.loc[S, 'delta_mean'] for S in SHOTS},
                    **{f'boot90_low_{S}': d.loc[S, 'boot90_low'] for S in SHOTS},
                    **{f'boot90_high_{S}': d.loc[S, 'boot90_high'] for S in SHOTS},
                    **{f'within_boot90_{S}': ok_boot[i] for i, S in enumerate(SHOTS)},
                })
    r1 = pd.DataFrame(r1)
    r1.to_csv(os.path.join(out_dir, 'reading_R1_shot_tolerance.csv'), index=False, float_format='%.6g')

    # R2 parity
    r2 = []
    for metric in METRICS:
        d = con[(con.contrast == 'q_minus_rbfcv') & (con.metric == metric)]
        for lev in ['exact'] + [f'{md}_{S}' for md in ['psd', 'raw'] for S in SHOTS]:
            x = d[d.level == lev]
            r2.append({
                'metric': metric, 'level': lev, 'n_cells': len(x),
                'behind_holm': int((x.verdict_holm == 'behind').sum()),
                'ahead_holm': int((x.verdict_holm == 'ahead').sum()),
                'no_difference_holm': int((x.verdict_holm == 'no detectable difference').sum()),
                'mean_delta_over_cells': float(x.delta_mean.mean()),
                'min_delta': float(x.delta_mean.min()),
                'max_delta': float(x.delta_mean.max()),
            })
    r2 = pd.DataFrame(r2)
    r2.to_csv(os.path.join(out_dir, 'reading_R2_parity.csv'), index=False, float_format='%.6g')

    # R3 kernel identity
    kcols = ['offdiag_mean', 'offdiag_median', 'frac_below_1e-3', 'frac_below_1e-6', 'S_snr1'] + \
            [f'z_S{S}' for S in EXT_SHOTS] + [f'blind_S{S}' for S in EXT_SHOTS]
    r3 = []
    for (m, q, b) in cells:
        d = kst[(kst.model == m) & (kst.q == q) & (kst.beta_name == b)]
        row = {'model': m, 'q': q, 'beta_name': b, 'n_subsets': len(d)}
        for c in ['S_half', 'S_z01']:
            v = d[c].to_numpy(float)
            fin = np.isfinite(v)
            row.update({
                f'{c}_geomean': float(np.exp(np.mean(np.log(v[fin])))) if fin.all() else np.inf,
                f'{c}_min': float(v.min()), f'{c}_max': float(v.max()),
            })
        for c in kcols:
            row[c] = float(d[c].mean())
        a = con[(con.contrast == 'auc_minus_half') & (con['mode'] == 'psd') & (con.model == m) & (con.q == q) & (con.beta_name == b)].set_index('shots')
        notsig = [S for S in SHOTS if S in a.index and not a.loc[S, 'p_holm'] < 0.05]
        row['largest_S_auc_not_above_half'] = max(notsig) if notsig else 0
        r3.append(row)
    r3 = pd.DataFrame(r3)
    r3.to_csv(os.path.join(out_dir, 'reading_R3_identity.csv'), index=False, float_format='%.6g')

    # Split-half stability (k=0..8 vs k=9..17) at 4096 PSD
    sh_rows = []
    for (m, q, b) in cells:
        ex = vec_of(m, q, b, 'q_exact', 0, 'test_f1')
        sm = vec_of(m, q, b, 'q_shots_psd', 4096, 'test_f1')
        d = (sm - ex).sort_index().values
        for h_name, sl in [('half1_0to8', slice(0, 9)), ('half2_9to17', slice(9, 18))]:
            dh = d[sl]
            lo, hi = boot_ci90(dh, rng_seed=0)
            sh_rows.append({
                'model': m, 'q': q, 'beta_name': b, 'half': h_name,
                'delta_mean': float(dh.mean()), 'boot90_low': lo, 'boot90_high': hi,
                'within_margin_boot90': bool(lo >= -MARGIN and hi <= MARGIN),
            })
    sh_df = pd.DataFrame(sh_rows)
    sh_df.to_csv(os.path.join(out_dir, 'split_half_summary.csv'), index=False, float_format='%.6g')

    # Decision JSON
    x4 = con[(con.contrast == 'shots_minus_exact') & (con.metric == 'test_f1') & (con['mode'] == 'psd') & (con.shots == 4096)]
    r2f = r2[r2.metric == 'test_f1'].set_index('level')
    psd_levels = ['exact'] + [f'psd_{s}' for s in SHOTS]
    auc_1024 = con[(con.contrast == 'shots_minus_exact') & (con.metric == 'test_auc') & (con['mode'] == 'psd') & (con.shots == 1024)]

    fto_r1 = pd.read_csv(os.path.join(FTO_DIR, 'reading_R1_shot_tolerance.csv'), dtype={'beta_name': str})
    fto_psd = fto_r1[(fto_r1.metric == 'test_f1') & (fto_r1['mode'] == 'psd')][CELL_COLS + ['S_tol']].rename(columns={'S_tol': 'S_tol_10seed'})
    r1_psd = r1[(r1.metric == 'test_f1') & (r1['mode'] == 'psd')].merge(fto_psd, on=CELL_COLS)

    decision = {
        'experiment': '2026-11_finite_shot_disjoint_pool',
        'status': 'post_hoc',
        'n_units': len(units),
        'T1_4096_shots': {
            'cells': int(len(x4)),
            'within_boot90': int(x4.within_margin_boot90.sum()),
            'within_t90': int(x4.within_margin_t90.sum()),
            'cells_outside_boot90': [
                f'{r.model} q={r.q} b={r.beta_name}: {r.delta_mean:+.4f} [{r.boot90_low:+.4f}, {r.boot90_high:+.4f}]'
                for r in x4[~x4.within_margin_boot90].itertuples()
            ],
        },
        'T2_S_tol_psd_same_boot90_vs_10seed': int((r1_psd.S_tol_boot90.astype(str) == r1_psd.S_tol_10seed.astype(str)).sum()),
        'T3_parity_psd': {
            'ahead_total': int(r2f.loc[psd_levels, 'ahead_holm'].sum()),
            'behind_by_level': {lev: int(r2f.loc[lev, 'behind_holm']) for lev in psd_levels},
        },
        'auc_drop_mean_1024_psd': float(auc_1024.delta_mean.mean()),
    }
    dec_txt = json.dumps(decision, indent=2) + '\n'
    check_clean(dec_txt, 'decision.json')
    with open(os.path.join(out_dir, 'decision.json'), 'w', encoding='utf-8') as f:
        f.write(dec_txt)

    # Summary + README
    lines = [
        '# Finite-shot sweep on 18 patient-disjoint pool subsets with training-only scaling (post hoc)',
        '',
        f"- Units completed: **{len(units)} / {N_UNITS}** (12 cells x 18 disjoint subsets of 2,370 patients, `train_only` MinMax).",
        f"- **T1 (4,096 shots, PSD, `[-0.02, +0.02]` F1)**: **{decision['T1_4096_shots']['within_boot90']} / 12** inside margin by 90% subset bootstrap (**{decision['T1_4096_shots']['within_t90']} / 12** by Student `t` 90% CI; stored 10-seed `finite_shot_train_only`: **12 / 12**). Outside boot90: {decision['T1_4096_shots']['cells_outside_boot90'] or ['none']}.",
        f"- **T2 (`S_tol` PSD boot90 vs 10-seed `finite_shot_train_only`)**: **{decision['T2_S_tol_psd_same_boot90_vs_10seed']} / 12** cells match.",
        f"- **T3 (parity vs tuned RBF, PSD, Holm F1)**: **{decision['T3_parity_psd']['ahead_total']}** `(cell, level)` pairs ahead; behind by level: `{decision['T3_parity_psd']['behind_by_level']}`.",
        f"- Mean test AUC change at 1,024 shots (PSD): **{decision['auc_drop_mean_1024_psd']:+.4f}**.",
        '',
        '## Per-cell 4,096-shot PSD F1 difference and S_tol',
        '',
        '| Model | q | beta | S_tol (boot90) | S_tol (10-seed) | 4,096 shots delta [boot90 CI] |',
        '|---|---|---|---|---|---|',
    ]
    for r in r1_psd.itertuples():
        lines.append(
            f"| `{r.model}` | {r.q} | `{r.beta_name}` | `{r.S_tol_boot90}` | `{r.S_tol_10seed}` | "
            f"`{r.delta_4096:+.4f} [{r.boot90_low_4096:+.4f}, {r.boot90_high_4096:+.4f}]` |"
        )
    lines += [
        '',
        '## Limits',
        '',
        '- Post hoc rerun on 18 patient-disjoint subsets of the 42,837-patient pool.',
        '- Ideal-device binomial shot noise only; quantum SVM fixed at `C = 1` balanced; tuned RBF comparator on its original 20-point grid.',
        '- Aggregates only; zero patient IDs, embeddings, or per-row scores.',
        '',
    ]
    md_txt = '\n'.join(lines)
    check_clean(md_txt, 'summary.md / README.md')
    with open(os.path.join(out_dir, 'summary.md'), 'w', encoding='utf-8') as f:
        f.write(md_txt)
    with open(os.path.join(out_dir, 'README.md'), 'w', encoding='utf-8') as f:
        f.write(md_txt)
    print(f'[fsd_aggregate] DONE: T1_boot90={decision["T1_4096_shots"]["within_boot90"]}/12 T3_ahead={decision["T3_parity_psd"]["ahead_total"]}', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--parts', default=os.path.join(HERE, 'parts'))
    ap.add_argument('--out', default=HERE)
    a = ap.parse_args()
    main(a.parts, a.out)
