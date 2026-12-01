#!/usr/bin/env python
"""
fst_aggregate.py -- results/2026-11_finite_shot_train_only: parts/*.csv -> the aggregate tables of the stored
design (results/2026-11_finite_shot/fs_aggregate.py, called unchanged on the part files of this folder), then
units.csv, variant_comparison.csv, decision.json and README.md by the readings T1 to T3 of RUNBOOK.md.
Reads aggregates only; no git.

  python fst_aggregate.py [--parts parts] [--out .]
"""
import argparse
import glob
import importlib.util
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
FS_DIR = os.path.join(REPO, 'results', '2026-11_finite_shot')
_spec = importlib.util.spec_from_file_location('fs_aggregate_stored', os.path.join(FS_DIR, 'fs_aggregate.py'))
fa = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fa)

KEY = ['model', 'q', 'beta_name', 'arm', 'shots', 'seed']
CELL = ['model', 'q', 'beta_name']
TOL = 1e-9            # both per_seed.csv files are written with 8 significant digits: equal values print equal
N_UNITS = 120
GROUPS = {'exact': ['q_exact'], 'psd': ['q_shots_psd'], 'raw': ['q_shots_raw'], 'rbf_cv': ['rbf_cv'], 'rbf_bal': ['rbf_bal']}
LV_PSD = ['exact'] + [f'psd_{S}' for S in fa.SHOTS]
LV_RAW = [f'raw_{S}' for S in fa.SHOTS]


def level(arm, shots):
    if arm == 'q_exact':
        return 'exact'
    if arm.startswith('q_shots_'):
        return f'{arm.replace("q_shots_", "")}_{int(shots)}'
    return arm


def read(path):
    return pd.read_csv(path, dtype={'beta_name': str})


def jsonable(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))


def cell_name(r):
    return f'{r.model} q{r.q} beta {"1" if r.beta_name == "1" else "rule"}'


def shots_minus_exact(c, metric, mode, shots):
    return c[(c.contrast == 'shots_minus_exact') & (c.metric == metric) & (c['mode'] == mode) & (c.shots == shots)]


def parity(c, metric, levels):
    return c[(c.contrast == 'q_minus_rbfcv') & (c.metric == metric) & (c.level.isin(levels))]


def main(parts_dir, out_dir):
    fa.main(parts_dir, out_dir)                                    # the stored aggregation, unchanged
    n_s = len(glob.glob(os.path.join(parts_dir, 'S_*.csv')))
    new, old = read(os.path.join(out_dir, 'per_seed.csv')), read(os.path.join(FS_DIR, 'per_seed.csv'))
    m = new.merge(old[KEY + ['test_f1', 'test_auc']], on=KEY, how='left', suffixes=('', '_stored'))
    m['level'] = [level(a, s) for a, s in zip(m.arm, m.shots)]
    n_unmatched = int(m.test_f1_stored.isna().sum())
    m['same'] = ((m.test_f1 - m.test_f1_stored).abs() <= TOL) & ((m.test_auc - m.test_auc_stored).abs() <= TOL)

    # ---------------- units: counts of the R files, and exact reproduction of the stored per-seed values
    r_files = sorted(glob.glob(os.path.join(parts_dir, 'R_*.csv')))
    units = pd.concat([read(f) for f in r_files], ignore_index=True).sort_values(CELL + ['seed']).reset_index(drop=True)
    units['features_equal'] = ((units.features_equal_train == 1) & (units.features_equal_test == 1)).astype(int)
    for g, arms in GROUPS.items():
        s = m[m.arm.isin(arms)].groupby(CELL + ['seed'])['same'].all().astype(int).rename(f'reproduces_stored_{g}').reset_index()
        units = units.merge(s, on=CELL + ['seed'], how='left')
    units.to_csv(os.path.join(out_dir, 'units.csv'), index=False, float_format='%.8g')

    # ---------------- training-only minus transductive, paired by seed, per cell and level
    vc = []
    for metric in ['test_f1', 'test_auc']:
        for (model, q, b, lev), g in m.groupby(CELL + ['level'], sort=False):
            g = g.sort_values('seed')
            a, s = g[metric].to_numpy(float), g[metric + '_stored'].to_numpy(float)
            d = a - s
            vc.append({'metric': metric, 'model': model, 'q': q, 'beta_name': b, 'level': lev, **fa.paired_row(a, s),
                       'n_seeds_changed': int((np.abs(d) > TOL).sum()), 'max_abs_diff': float(np.abs(d).max())})
    vc = pd.DataFrame(vc)
    vc.to_csv(os.path.join(out_dir, 'variant_comparison.csv'), index=False, float_format='%.8g')

    # ---------------- readings
    con, con_old = read(os.path.join(out_dir, 'contrasts.csv')), read(os.path.join(FS_DIR, 'contrasts.csv'))
    r1, r1_old = read(os.path.join(out_dir, 'reading_R1_shot_tolerance.csv')), read(os.path.join(FS_DIR, 'reading_R1_shot_tolerance.csv'))

    x, xo = shots_minus_exact(con, 'test_f1', 'psd', 4096), shots_minus_exact(con_old, 'test_f1', 'psd', 4096)
    t1 = {'cells': int(len(x)), 'within_margin': int(x.within_margin_t90.sum()),
          'holds': bool(len(x) == 12 and x.within_margin_t90.all()),
          'largest_abs_interval_bound': float(np.maximum(x.t90_low.abs(), x.t90_high.abs()).max()),
          'largest_abs_mean': float(x.delta_mean.abs().max()),
          'cells_outside': [f'{cell_name(r)}: {r.delta_mean:+.4f} [{r.t90_low:+.4f}, {r.t90_high:+.4f}]'
                            for r in x[~x.within_margin_t90].itertuples()],
          'stored_within_margin': int(xo.within_margin_t90.sum()),
          'stored_largest_abs_interval_bound': float(np.maximum(xo.t90_low.abs(), xo.t90_high.abs()).max()),
          'stored_largest_abs_mean': float(xo.delta_mean.abs().max())}

    t2 = {}
    for mode in ['psd', 'raw']:
        a = r1[(r1.metric == 'test_f1') & (r1['mode'] == mode)][CELL + ['S_tol']].copy()
        b = r1_old[(r1_old.metric == 'test_f1') & (r1_old['mode'] == mode)][CELL + ['S_tol']].rename(columns={'S_tol': 'S_tol_stored'})
        j = a.merge(b, on=CELL)
        j['S_tol'], j['S_tol_stored'] = j.S_tol.astype(str), j.S_tol_stored.astype(str)
        t2[mode] = {'cells': int(len(j)), 'same_as_stored': int((j.S_tol == j.S_tol_stored).sum()),
                    'S_tol_counts': {str(k): int(v) for k, v in j.S_tol.value_counts().sort_index().items()},
                    'S_tol_counts_stored': {str(k): int(v) for k, v in j.S_tol_stored.value_counts().sort_index().items()},
                    'moved': [f'{cell_name(r)}: {r.S_tol_stored} -> {r.S_tol}' for r in j[j.S_tol != j.S_tol_stored].itertuples()]}

    d, do = parity(con, 'test_f1', LV_PSD), parity(con_old, 'test_f1', LV_PSD)
    everything = con[con.contrast == 'q_minus_rbfcv']
    t3 = {'pairs': int(len(d)), 'ahead': int((d.verdict_holm == 'ahead').sum()),
          'holds': bool(len(d) == 12 * len(LV_PSD) and (d.verdict_holm != 'ahead').all()),
          'behind_by_level': {lv: int(((d.level == lv) & (d.verdict_holm == 'behind')).sum()) for lv in LV_PSD},
          'behind_by_level_stored': {lv: int(((do.level == lv) & (do.verdict_holm == 'behind')).sum()) for lv in LV_PSD},
          'ahead_auc': int((parity(con, 'test_auc', LV_PSD).verdict_holm == 'ahead').sum()),
          'ahead_no_projection_f1': int((parity(con, 'test_f1', LV_RAW).verdict_holm == 'ahead').sum()),
          'ahead_no_projection_auc': int((parity(con, 'test_auc', LV_RAW).verdict_holm == 'ahead').sum()),
          'ahead_unadjusted_p_any_level_any_metric': int(((everything.p_signflip < 0.05) & (everything.delta_mean > 0)).sum())}

    eq, ne = units[units.features_equal == 1], units[units.features_equal == 0]
    ve = vc[(vc.metric == 'test_f1') & (vc.level == 'exact')]
    desc = {'auc_change_1024_mean_over_cells': float(shots_minus_exact(con, 'test_auc', 'psd', 1024).delta_mean.mean()),
            'auc_change_1024_mean_over_cells_stored': float(shots_minus_exact(con_old, 'test_auc', 'psd', 1024).delta_mean.mean()),
            'no_projection_within_margin_1024': int(shots_minus_exact(con, 'test_f1', 'raw', 1024).within_margin_t90.sum()),
            'no_projection_within_margin_1024_stored': int(shots_minus_exact(con_old, 'test_f1', 'raw', 1024).within_margin_t90.sum()),
            'units': int(len(units)), 'units_expected': N_UNITS, 'S_parts': int(n_s),
            'per_seed_rows_without_stored_match': n_unmatched,
            'units_features_equal': int(len(eq)), 'units_with_test_rows_outside': int((units.test_rows_outside_range > 0).sum()),
            'max_test_rows_outside': int(units.test_rows_outside_range.max()),
            'max_test_values_outside': int(units.test_values_outside_range.max()),
            'mean_n_test': float(units.n_test.mean()), 'max_abs_test_feature': float(units.max_abs_test_feature.max()),
            'equal_feature_units_reproducing_stored': {g: int(eq[f'reproduces_stored_{g}'].sum()) for g in GROUPS},
            'other_units_reproducing_stored': {g: int(ne[f'reproduces_stored_{g}'].sum()) for g in GROUPS},
            'other_units': int(len(ne)),
            'exact_f1_variant_difference_min_mean': float(ve.delta_mean.min()),
            'exact_f1_variant_difference_max_mean': float(ve.delta_mean.max()),
            'exact_f1_variant_difference_lowest_t90': float(ve.t90_low.min()),
            'exact_f1_variant_difference_highest_t90': float(ve.t90_high.max()),
            'largest_abs_variant_difference_f1_any_level': float(vc[vc.metric == 'test_f1'].delta_mean.abs().max()),
            'largest_abs_variant_difference_auc_any_level': float(vc[vc.metric == 'test_auc'].delta_mean.abs().max())}
    status = 'COMPLETE' if (len(units) == N_UNITS and n_s == N_UNITS and n_unmatched == 0) else 'INCOMPLETE'
    dec = {'status': status, 'margin_f1': fa.MARGIN, 'T1': t1, 'T2': t2, 'T3': t3, 'reported_without_a_rule': desc}
    with open(os.path.join(out_dir, 'decision.json'), 'w') as f:
        json.dump(dec, f, indent=1, default=jsonable)
        f.write('\n')
    write_readme(out_dir, dec)
    print(json.dumps(dec, indent=1, default=jsonable))


def write_readme(out_dir, dec):
    t1, t2, t3, d = dec['T1'], dec['T2'], dec['T3'], dec['reported_without_a_rule']
    L = ['# Finite-shot sweep with the MinMax step fitted on the training rows only (post hoc), results', '',
         f'Status: **{dec["status"]}** ({d["units"]} of {d["units_expected"]} units). Design and the readings T1 to T3 were fixed in '
         '`RUNBOOK.md` and pushed before any job of this folder. This file is written by `fst_aggregate.py` from the aggregate '
         'tables; each reading below is the runbook sentence for the outcome observed. Tables of the stored design, computed on '
         'this folder: `summary.md`.', '',
         '## What was run', '',
         'Arm S of `results/2026-11_finite_shot` (2 encoders x 6 cells x 10 seeds, shots 64 to 16,384, 20 replicates, same random '
         'streams, same kernels and classifiers) with one change: the MinMax step is fitted on the training rows only '
         '(`fix_leakage=True`). The stored `fs_run.py` and `fs_aggregate.py` are imported unchanged. Post hoc sensitivity analysis '
         'on the seeds and rows of the stored sweep; ideal-device sampling noise only, no hardware.', '',
         '## Readings', '']
    if t1['holds']:
        L += [f'- **T1 (primary): holds.** With the MinMax step fitted on training rows only, 4,096 shots again keep the interval '
              f'inside the margin in all 12 cells ({t1["within_margin"]} of {t1["cells"]}; margin {dec["margin_f1"]} F1, Student t 90 percent '
              f'interval over 10 seeds, projected arm). Largest absolute interval bound {t1["largest_abs_interval_bound"]:.4f}, largest '
              f'absolute mean {t1["largest_abs_mean"]:.4f} (stored sweep: {t1["stored_within_margin"]} of 12, '
              f'{t1["stored_largest_abs_interval_bound"]:.4f} and {t1["stored_largest_abs_mean"]:.4f}).']
    else:
        L += [f'- **T1 (primary): does not hold in every cell.** With the MinMax step fitted on training rows only, 4,096 shots keep '
              f'the interval inside the margin in {t1["within_margin"]} of {t1["cells"]} cells (stored sweep: {t1["stored_within_margin"]} of 12). '
              f'Outside: {"; ".join(t1["cells_outside"])}. The sentence of the paper is changed to say so.']
    for mode, name in [('psd', 'projected arm'), ('raw', 'arm without projection')]:
        x = t2[mode]
        cnt = ', '.join(f'{k}: {v}' for k, v in x['S_tol_counts'].items())
        cnt_o = ', '.join(f'{k}: {v}' for k, v in x['S_tol_counts_stored'].items())
        L += [f'- **T2, shot tolerance, {name}.** S_tol is the same as in the stored sweep in {x["same_as_stored"]} of {x["cells"]} cells. '
              f'Cells per S_tol: {cnt} (stored: {cnt_o}). Moved: {"; ".join(x["moved"]) if x["moved"] else "none"}.']
    beh = ', '.join(f'{k} {v}' for k, v in t3['behind_by_level'].items())
    beh_o = ', '.join(f'{k} {v}' for k, v in t3['behind_by_level_stored'].items())
    if t3['holds']:
        L += [f'- **T3, parity under sampling: holds.** At no level is any of these cells ahead of the tuned RBF SVM ({t3["ahead"]} of '
              f'{t3["pairs"]} cell and level pairs, Holm, test F1). Cells behind per level: {beh} (stored: {beh_o}).']
    else:
        L += [f'- **T3, parity under sampling: corrected.** The quantum SVM is ahead of the tuned RBF SVM in {t3["ahead"]} of {t3["pairs"]} '
              f'cell and level pairs (Holm, test F1). Cells behind per level: {beh} (stored: {beh_o}).']
    er, orr = d['equal_feature_units_reproducing_stored'], d['other_units_reproducing_stored']
    L += ['', '## Reported without a rule', '',
          f'- Ahead of the tuned RBF SVM on AUC (projected arm, Holm): {t3["ahead_auc"]} pairs; arm without projection: '
          f'{t3["ahead_no_projection_f1"]} on F1 and {t3["ahead_no_projection_auc"]} on AUC; with the unadjusted p, any level and metric: '
          f'{t3["ahead_unadjusted_p_any_level_any_metric"]}.',
          f'- Mean change of test AUC at 1,024 shots over the 12 cells: {d["auc_change_1024_mean_over_cells"]:+.4f} '
          f'(stored: {d["auc_change_1024_mean_over_cells_stored"]:+.4f}).',
          f'- Arm without projection at 1,024 shots: the interval is inside the margin in {d["no_projection_within_margin_1024"]} of 12 cells '
          f'(stored: {d["no_projection_within_margin_1024_stored"]}).',
          f'- Features: {d["units_features_equal"]} of {d["units"]} units have features equal to the transductive variant (no test value '
          f'outside the training range); {d["units_with_test_rows_outside"]} units have at least one test row outside, at most '
          f'{d["max_test_rows_outside"]} rows of about {d["mean_n_test"]:.0f} and {d["max_test_values_outside"]} values; largest absolute '
          f'test feature {d["max_abs_test_feature"]:.3f}.',
          f'- Of the {d["units_features_equal"]} units with equal features, the stored per-seed values are reproduced exactly in '
          f'{er["exact"]} (exact kernel), {er["psd"]} (sampled, projected), {er["raw"]} (sampled, no projection), {er["rbf_cv"]} (tuned RBF) '
          f'and {er["rbf_bal"]} (RBF at C = 1). Of the other {d["other_units"]} units: {orr["exact"]}, {orr["psd"]}, {orr["raw"]}, '
          f'{orr["rbf_cv"]} and {orr["rbf_bal"]}.',
          f'- Exact-kernel test F1, training-only minus transductive, per cell: mean difference from '
          f'{d["exact_f1_variant_difference_min_mean"]:+.4f} to {d["exact_f1_variant_difference_max_mean"]:+.4f}; the 90 percent intervals '
          f'over all cells lie within [{d["exact_f1_variant_difference_lowest_t90"]:+.4f}, {d["exact_f1_variant_difference_highest_t90"]:+.4f}]. '
          f'Largest absolute mean difference at any level: {d["largest_abs_variant_difference_f1_any_level"]:.4f} F1, '
          f'{d["largest_abs_variant_difference_auc_any_level"]:.4f} AUC (`variant_comparison.csv`).',
          '- `repro_check.csv` compares the exact arm with the reported transductive files; here it measures the preprocessing effect.',
          '', '## Limits', '',
          '- Post hoc, same seeds and rows as the stored sweep: a sensitivity analysis of one preprocessing step, with no fresh rows.',
          '- Ideal-device sampling noise only; C = 1 for the quantum SVM; about 237 test rows per seed.',
          '- The cells above 64 qubits (`results/2026-11_finite_shot_large_q`) keep the transductive step.',
          '- No advantage claim follows from any outcome.', '',
          '## Files', '',
          '`RUNBOOK.md` (design and readings, pushed first), `fst_run.py`, `fst_aggregate.py`, `fst_job.sbatch`, `fst_unit.sbatch`, '
          '`fst_agg.sbatch`, `decision.json`, `units.csv`, `variant_comparison.csv`, the tables of the stored design (`per_seed.csv`, '
          '`cell_summary.csv`, `contrasts.csv`, `reading_R1_shot_tolerance.csv`, `reading_R2_parity.csv`, `reading_R3_identity.csv`, '
          '`repro_check.csv`, `all_replicates.csv`, `kernel_shots_per_seed.csv`, `summary.md`), `REPRODUCE.md`, `jobs_submitted.txt`, '
          '`checksums.md5`, `parts_checksums.md5`. Part files and logs stay on the cluster. No kernel, feature, label, prediction or row '
          'identifier is stored.']
    with open(os.path.join(out_dir, 'README.md'), 'w') as f:
        f.write('\n'.join(L) + '\n')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--parts', default=os.path.join(HERE, 'parts'))
    ap.add_argument('--out', default=HERE)
    a = ap.parse_args()
    main(a.parts, a.out)
