#!/usr/bin/env python
"""
pc_aggregate.py -- results/2026-11_proposition_classifier: parts/P_*.csv -> per_seed.csv, contrasts.csv,
cells.csv, trend.csv, repro_check.csv, decision.json and README.md, by the readings P1 to P3 of RUNBOOK.md.
Statistics and the verdict rule are the functions of results/2026-11_scale_v3/aggregate.py, imported
unchanged.  Reads aggregates only; no git.

  python pc_aggregate.py [--parts parts] [--out .] [--entry entry]

Amendment 2 of RUNBOOK.md: when the files of pc_entry.py are present, the entry-level columns (relative error
of the exponent, measured constant, difference of kernel entries on the training pairs) are taken from that
pass (exact differences, pairs with an exponent below 1e-9 left out of the ratios) and written to
entry_level.csv; the first values stay in per_seed.csv as *_first_pass.  No other column changes.
"""
import argparse
import glob
import importlib.util
import json
import os
import warnings

import numpy as np
import pandas as pd
from scipy import stats as sps

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
SC_DIR = os.path.join(REPO, 'results', '2026-11_scale_v3')
_spec = importlib.util.spec_from_file_location('scale_v3_aggregate_stored', os.path.join(SC_DIR, 'aggregate.py'))
ag = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ag)

MODELS, Q_ORDER, RULE = ag.MODELS, ag.Q_ORDER, ag.RULE
APPLIES_MIN_Q = 256               # under the rule eta = 4 / sqrt(q) <= 1/4 from 256 qubits (training rows)
AGREE_MIN = 0.95
N_UNITS = 330
SETTINGS = ['cv', 'c1']
TAGS = ['QG', 'QI', 'GI', 'Q_rbfcv', 'Q_rbfbal', 'G_rbfcv', 'G_rbfbal', 'I_rbfcv', 'I_rbfbal']
VERDICTS = ['EQUIVALENT', 'DIFFERENT', 'NOT SETTLED']
ENC = ag.ENC
UNIT = ['model', 'q_label', 'seed', 'beta_name']
ENTRY_COLS = ['mean_rel_err_exponent', 'max_rel_err_exponent', 'max_ratio_eta_D2', 'mean_abs_dK_G', 'max_abs_dK_G']
ENTRY_EXTRA = ['n_pairs_exponent_zero', 'n_pairs_exponent_below_floor', 'max_abs_neglnK_left_out_pairs',
               'max_exponent_left_out_pairs', 'max_abs_exponent_diff_first_formula', 'max_abs_kernel_diff_first_formula']


def jsonable(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))


def simple(v):
    if v.startswith('PARITY'):
        return 'EQUIVALENT'
    if v.startswith('QUANTUM'):
        return 'DIFFERENT'
    return 'NOT SETTLED' if v == 'NOT SHOWN' else v


def count(d):
    return {v: int((d.verdict == v).sum()) for v in VERDICTS}


def cname(r):
    return f'{ENC[r.model]} q = {r.q_label}'


def main(parts_dir, out_dir, entry_dir):
    files = sorted(glob.glob(os.path.join(parts_dir, 'P_*.csv')))
    if not files:
        raise SystemExit(f'no parts in {parts_dir}')
    df = pd.concat([pd.read_csv(f, dtype={'beta_name': str, 'q_label': str, 'rbfcv_gamma': str}) for f in files], ignore_index=True)
    df['q_order'] = df.q_label.map({q: i for i, q in enumerate(Q_ORDER)})
    df['arm_order'] = (df.beta_name != RULE).astype(int)
    df['model_order'] = df.model.map({m: i for i, m in enumerate(MODELS)})
    df = df.sort_values(['arm_order', 'model_order', 'q_order', 'seed']).reset_index(drop=True)
    e_files = sorted(glob.glob(os.path.join(entry_dir, 'E_*.csv')))
    entry_pass = None
    if e_files:
        en = pd.concat([pd.read_csv(f, dtype={'beta_name': str, 'q_label': str}) for f in e_files], ignore_index=True)
        en = df[UNIT].merge(en, on=UNIT, how='inner')              # the order of the units of this folder
        en.to_csv(os.path.join(out_dir, 'entry_level.csv'), index=False, float_format='%.8g')
        first = df[ENTRY_COLS].copy()
        df = df.rename(columns={c: c + '_first_pass' for c in ENTRY_COLS})
        df = df.merge(en[UNIT + ENTRY_COLS + ENTRY_EXTRA], on=UNIT, how='left')
        got = df.max_rel_err_exponent.notna()
        big = (first.max_rel_err_exponent > 2.0 * df.max_rel_err_exponent) & got
        entry_pass = {'unit_arms': int(got.sum()), 'unit_arms_expected': int(len(df)),
                      'pairs_left_out': int(df.n_pairs_exponent_below_floor.sum()),
                      'pairs_with_exponent_exactly_zero': int(df.n_pairs_exponent_zero.sum()),
                      'unit_arms_with_pairs_left_out': int((df.n_pairs_exponent_below_floor > 0).sum()),
                      'units_with_pairs_left_out': sorted({f'{r.model} seed {r.seed}' for r in df[df.n_pairs_exponent_below_floor > 0].itertuples()}),
                      'largest_abs_neglnK_of_a_pair_left_out': float(df.max_abs_neglnK_left_out_pairs.max()),
                      'largest_exponent_of_a_pair_left_out': float(df.max_exponent_left_out_pairs.max()),
                      'largest_exponent_difference_between_formulas': float(df.max_abs_exponent_diff_first_formula.max()),
                      'largest_kernel_difference_between_formulas': float(df.max_abs_kernel_diff_first_formula.max()),
                      'unit_arms_where_first_maximum_was_more_than_twice': int(big.sum()),
                      'first_pass_largest_rel_err_exponent': float(first.max_rel_err_exponent.max()),
                      'first_pass_largest_constant': float(first.max_ratio_eta_D2.max()),
                      'largest_abs_change_of_mean_rel_err': float((first.mean_rel_err_exponent - df.mean_rel_err_exponent).abs().max())}
    for s in SETTINGS:
        for tag in TAGS:
            df[f'agree_{s}_{tag}'] = 1.0 - df[f'ndiff_{s}_{tag}'] / df['N_test']
    df.drop(columns=['q_order', 'arm_order', 'model_order']).to_csv(os.path.join(out_dir, 'per_seed.csv'), index=False, float_format='%.8g')
    n_units = int(df[df.beta_name == RULE].shape[0])

    # ---------------- reproduction gate against the scale experiment (reported, not a filter)
    sc_all = pd.read_csv(os.path.join(SC_DIR, 'scale_all.csv'), dtype={'beta_name': str, 'q_label': str})
    cols = ['qsvm_bal_test_f1', 'qsvm_bal_test_auc', 'qcv_test_f1', 'qcv_test_auc', 'qcv_C', 'rbfcv_test_f1', 'rbfcv_test_auc', 'rbf_bal_test_f1']
    ref = sc_all[sc_all.prep == 'train_only'][['model', 'q_label', 'seed', 'beta_name'] + cols].rename(columns={c: 'ref_' + c for c in cols})
    m = df.merge(ref, on=['model', 'q_label', 'seed', 'beta_name'], how='left')
    chk = []
    for mine, theirs in [('Q_c1_test_f1', 'qsvm_bal_test_f1'), ('Q_c1_test_auc', 'qsvm_bal_test_auc'), ('Q_cv_test_f1', 'qcv_test_f1'),
                         ('Q_cv_test_auc', 'qcv_test_auc'), ('Q_cv_C', 'qcv_C'), ('rbfcv_test_f1', 'rbfcv_test_f1'),
                         ('rbfcv_test_auc', 'rbfcv_test_auc'), ('rbfbal_test_f1', 'rbf_bal_test_f1')]:
        x = m[m['ref_' + theirs].notna()]
        d = (x[mine] - x['ref_' + theirs]).abs()
        chk.append({'column': mine, 'reference_column': theirs, 'reference': 'results/2026-11_scale_v3/scale_all.csv (train_only)',
                    'n_matched': int(len(x)), 'n_equal': int((d <= 1e-9).sum()), 'max_abs_diff': float(d.max()) if len(d) else np.nan})
    chk = pd.DataFrame(chk)
    chk.to_csv(os.path.join(out_dir, 'repro_check.csv'), index=False, float_format='%.3g')

    # ---------------- contrasts (paired over seeds; Holm over the q of an encoder)
    con = []
    for arm in [RULE, '1']:
        for model in MODELS:
            for ql in Q_ORDER:
                g = df[(df.beta_name == arm) & (df.model == model) & (df.q_label == ql)].sort_values('seed')
                if g.empty:
                    continue
                for s in SETTINGS:
                    for other in ['G', 'I', 'rbfcv']:
                        for metric in ['f1', 'auc']:
                            a = g[f'Q_{s}_test_{metric}'].to_numpy(float)
                            b = (g[f'rbfcv_test_{metric}'] if other == 'rbfcv' else g[f'{other}_{s}_test_{metric}']).to_numpy(float)
                            con.append({'beta_name': arm, 'model': model, 'q_label': ql, 'q': int(g.q.iloc[0]), 'setting': s,
                                        'contrast': f'Q_minus_{other}', 'metric': metric, 'a_mean': float(a.mean()),
                                        'b_mean': float(b.mean()), **ag.paired_stats(a - b)})
    con = pd.DataFrame(con)
    con['p_tost_holm'], con['p_ttest_holm'], con['family_size'] = np.nan, np.nan, 0
    for _, gi in con.groupby(['beta_name', 'model', 'setting', 'contrast', 'metric']).groups.items():
        con.loc[gi, 'p_tost_holm'] = ag.holm(con.loc[gi, 'p_tost'].to_numpy())
        con.loc[gi, 'p_ttest_holm'] = ag.holm(con.loc[gi, 'p_ttest'].to_numpy())
        con.loc[gi, 'family_size'] = len(gi)
    con['verdict_scale_rule'] = con.apply(ag.verdict, axis=1)
    con['verdict'] = con.verdict_scale_rule.map(simple)
    con['within_margin_ci90'] = (con.ci90_lo >= -ag.MARGIN) & (con.ci90_hi <= ag.MARGIN)
    con.to_csv(os.path.join(out_dir, 'contrasts.csv'), index=False, float_format='%.8g')

    # ---------------- cells (means over seeds)
    cells = []
    for (arm, model, ql), g in df.groupby(['beta_name', 'model', 'q_label'], sort=False):
        r = {'beta_name': arm, 'model': model, 'q_label': ql, 'q': int(g.q.iloc[0]), 'n_seeds': int(len(g)),
             'eta_train': float(g.eta_train.mean()), 'eta_test_max': float(g.eta_test.max()),
             'proposition_applies': int(arm == RULE and int(g.q.iloc[0]) >= APPLIES_MIN_Q),
             'n_test_total': int(g.N_test.sum())}
        for c in ['mean_rel_err_exponent', 'mean_abs_dK_G', 'mean_abs_dK_I', 'mean_abs_dK_G_test', 'offdiag_median', 'frac_below_1e-3']:
            r[c] = float(g[c].mean())
        for c in ['max_rel_err_exponent', 'max_ratio_eta_D2', 'max_abs_dK_G', 'max_abs_dK_I', 'max_abs_dK_G_test']:
            r[c] = float(g[c].max())
        for s in SETTINGS:
            for tag in TAGS:
                r[f'agree_{s}_{tag}'] = float(g[f'agree_{s}_{tag}'].mean())
            for tag in ['QG', 'QI', 'Q_rbfcv', 'Q_rbfbal']:
                r[f'ndiff_{s}_{tag}_total'] = int(g[f'ndiff_{s}_{tag}'].sum())
                r[f'corr_{s}_{tag}'] = float(g[f'corr_{s}_{tag}'].mean())
            r[f'agree_{s}_QG_min_seed'] = float(g[f'agree_{s}_QG'].min())
            r[f'seeds_QG_above_rbfcv_{s}'] = int((g[f'agree_{s}_QG'] > g[f'agree_{s}_Q_rbfcv']).sum())
            r[f'seeds_QG_above_rbfbal_{s}'] = int((g[f'agree_{s}_QG'] > g[f'agree_{s}_Q_rbfbal']).sum())
            r[f'seeds_identical_QG_{s}'] = int((g[f'ndiff_{s}_QG'] == 0).sum())
            for k in ['Q', 'G', 'I']:
                r[f'{k}_{s}_f1'] = float(g[f'{k}_{s}_test_f1'].mean())
                r[f'{k}_{s}_auc'] = float(g[f'{k}_{s}_test_auc'].mean())
        r['seeds_same_C_QG'] = int((g.Q_cv_C == g.G_cv_C).sum())
        r['seeds_refit_equal'] = int(((g.Q_cv_refit_equal == 1) & (g.G_cv_refit_equal == 1) & (g.I_cv_refit_equal == 1)).sum())
        r['rbfcv_f1'], r['rbfcv_auc'] = float(g.rbfcv_test_f1.mean()), float(g.rbfcv_test_auc.mean())
        r['rbfbal_f1'] = float(g.rbfbal_test_f1.mean())
        cells.append(r)
    cells = pd.DataFrame(cells)
    cells.to_csv(os.path.join(out_dir, 'cells.csv'), index=False, float_format='%.8g')

    # ---------------- P3: trend with q under the rule
    trend = []
    cr = cells[cells.beta_name == RULE]
    for model in MODELS:
        c = cr[cr.model == model].sort_values('q')
        for col, alt in [('agree_c1_QG', 'greater'), ('agree_cv_QG', 'greater'), ('corr_c1_QG', 'greater'),
                         ('mean_rel_err_exponent', 'less'), ('agree_c1_Q_rbfcv', 'greater')]:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                res = sps.spearmanr(c.q.to_numpy(float), c[col].to_numpy(float), alternative=alt)
            trend.append({'model': model, 'quantity': col, 'alternative': alt, 'n_q': int(len(c)), 'spearman_rho': float(res[0]),
                          'p_one_sided': float(res[1]), 'value_at_smallest_q': float(c[col].iloc[0]),
                          'value_at_largest_q': float(c[col].iloc[-1]), 'min': float(c[col].min()), 'max': float(c[col].max())})
    trend = pd.DataFrame(trend)
    trend.to_csv(os.path.join(out_dir, 'trend.csv'), index=False, float_format='%.6g')

    # ---------------- readings
    rule = con[con.beta_name == RULE]

    def sel(contrast, s, metric, arm=None):
        d = rule if arm is None else con[con.beta_name == arm]
        return d[(d.contrast == contrast) & (d.setting == s) & (d.metric == metric)]

    prim = sel('Q_minus_G', 'cv', 'f1')
    app = prim[prim.q >= APPLIES_MIN_Q]
    noteq = prim[prim.verdict != 'EQUIVALENT']
    p1 = {'cells_applies': int(len(app)), 'verdicts_applies': count(app), 'cells_all': int(len(prim)), 'verdicts_all': count(prim),
          'holds': bool(len(app) == 9 and (app.verdict == 'EQUIVALENT').all()),
          'largest_abs_mean_diff_applies': float(app.mean_diff.abs().max()), 'largest_abs_mean_diff_all': float(prim.mean_diff.abs().max()),
          'ci90_lowest_all': float(prim.ci90_lo.min()), 'ci90_highest_all': float(prim.ci90_hi.max()),
          'ci90_lowest_applies': float(app.ci90_lo.min()), 'ci90_highest_applies': float(app.ci90_hi.max()),
          'cells_not_equivalent': [f'{cname(r)}: {r.mean_diff:+.4f} [{r.ci90_lo:+.4f}, {r.ci90_hi:+.4f}] {r.verdict}' for r in noteq.itertuples()],
          'beside': {f'Q_minus_{o}_{s}_{mt}': {'applies': count(sel(f'Q_minus_{o}', s, mt)[sel(f'Q_minus_{o}', s, mt).q >= APPLIES_MIN_Q]),
                                              'all': count(sel(f'Q_minus_{o}', s, mt)),
                                              'largest_abs_mean_diff_all': float(sel(f'Q_minus_{o}', s, mt).mean_diff.abs().max())}
                     for o in ['G', 'I'] for s in SETTINGS for mt in ['f1', 'auc']}}
    ca = cr[cr.q >= APPLIES_MIN_Q]

    def rng(d, col):
        return [float(d[col].min()), float(d[col].max())]

    p2 = {'threshold': AGREE_MIN,
          'share_range_applies': rng(ca, 'agree_c1_QG'), 'share_range_all': rng(cr, 'agree_c1_QG'),
          'cells_at_or_above_threshold_applies': int((ca.agree_c1_QG >= AGREE_MIN).sum()), 'cells_applies': int(len(ca)),
          'cells_at_or_above_threshold_all': int((cr.agree_c1_QG >= AGREE_MIN).sum()), 'cells_all': int(len(cr)),
          'holds_applies': bool(len(ca) == 9 and (ca.agree_c1_QG >= AGREE_MIN).all()),
          'pooled_share_applies': float(1.0 - ca.ndiff_c1_QG_total.sum() / ca.n_test_total.sum()),
          'pooled_share_all': float(1.0 - cr.ndiff_c1_QG_total.sum() / cr.n_test_total.sum()),
          'rows_different_applies': int(ca.ndiff_c1_QG_total.sum()), 'rows_applies': int(ca.n_test_total.sum()),
          'rows_different_all': int(cr.ndiff_c1_QG_total.sum()), 'rows_all': int(cr.n_test_total.sum()),
          'units_identical_predictions_applies': int(ca.seeds_identical_QG_c1.sum()), 'units_applies': int(ca.n_seeds.sum()),
          'units_identical_predictions_all': int(cr.seeds_identical_QG_c1.sum()), 'units_all': int(cr.n_seeds.sum()),
          'lowest_share_single_seed_all': float(cr.agree_c1_QG_min_seed.min()),
          'tuned_rbf_share_range_applies': rng(ca, 'agree_c1_Q_rbfcv'), 'tuned_rbf_share_range_all': rng(cr, 'agree_c1_Q_rbfcv'),
          'default_rbf_share_range_applies': rng(ca, 'agree_c1_Q_rbfbal'), 'default_rbf_share_range_all': rng(cr, 'agree_c1_Q_rbfbal'),
          'pooled_share_tuned_rbf_all': float(1.0 - cr.ndiff_c1_Q_rbfcv_total.sum() / cr.n_test_total.sum()),
          'pooled_share_default_rbf_all': float(1.0 - cr.ndiff_c1_Q_rbfbal_total.sum() / cr.n_test_total.sum()),
          'cells_share_above_tuned_rbf_all': int((cr.agree_c1_QG > cr.agree_c1_Q_rbfcv).sum()),
          'cells_share_above_default_rbf_all': int((cr.agree_c1_QG > cr.agree_c1_Q_rbfbal).sum()),
          'fewest_seeds_above_tuned_rbf_in_a_cell': int(cr.seeds_QG_above_rbfcv_c1.min()),
          'fewest_seeds_above_default_rbf_in_a_cell': int(cr.seeds_QG_above_rbfbal_c1.min()),
          'isotropic_share_range_all': rng(cr, 'agree_c1_QI'),
          'isotropic_pooled_share_all': float(1.0 - cr.ndiff_c1_QI_total.sum() / cr.n_test_total.sum()),
          'with_inner_cv_share_range_all': rng(cr, 'agree_cv_QG'),
          'with_inner_cv_pooled_share_all': float(1.0 - cr.ndiff_cv_QG_total.sum() / cr.n_test_total.sum()),
          'units_same_C_all': int(cr.seeds_same_C_QG.sum()),
          'mean_decision_correlation_range_all': rng(cr, 'corr_c1_QG')}
    p3 = {}
    for model in MODELS:
        t = trend[(trend.model == model) & (trend.quantity == 'agree_c1_QG')].iloc[0]
        ok = bool(np.isfinite(t.spearman_rho) and t.spearman_rho > 0 and t.p_one_sided < 0.05)
        p3[model] = {'spearman_rho': float(t.spearman_rho), 'p_one_sided': float(t.p_one_sided), 'grows': ok,
                     'share_at_smallest_q': float(t.value_at_smallest_q), 'share_at_largest_q': float(t.value_at_largest_q)}
    entry = {'mean_rel_err_exponent_range_applies': rng(ca, 'mean_rel_err_exponent'),
             'max_rel_err_exponent_applies': float(ca.max_rel_err_exponent.max()),
             'mean_rel_err_exponent_range_all': rng(cr, 'mean_rel_err_exponent'),
             'max_rel_err_exponent_all': float(cr.max_rel_err_exponent.max()),
             'largest_measured_constant_applies': float(ca.max_ratio_eta_D2.max()),
             'largest_measured_constant_all': float(cr.max_ratio_eta_D2.max()),
             'max_abs_dK_G_train_all': float(cr.max_abs_dK_G.max()), 'max_abs_dK_G_test_all': float(cr.max_abs_dK_G_test.max()),
             'largest_test_angle_all': float(cr.eta_test_max.max()), 'largest_test_angle_applies': float(ca.eta_test_max.max())}
    refc = sel('Q_minus_rbfcv', 'cv', 'f1')
    c1 = cells[cells.beta_name == '1']
    b1 = {}
    if len(c1):
        b1 = {'cells': int(len(c1)), 'share_range': rng(c1, 'agree_c1_QG'),
              'pooled_share': float(1.0 - c1.ndiff_c1_QG_total.sum() / c1.n_test_total.sum()),
              'tuned_rbf_share_range': rng(c1, 'agree_c1_Q_rbfcv'), 'mean_rel_err_exponent_range': rng(c1, 'mean_rel_err_exponent'),
              'verdicts_F1_inner_cv': count(sel('Q_minus_G', 'cv', 'f1', arm='1')),
              'largest_abs_mean_diff_F1_inner_cv': float(sel('Q_minus_G', 'cv', 'f1', arm='1').mean_diff.abs().max())}
    status = 'COMPLETE' if (n_units == N_UNITS and len(prim) == 33 and (cr.n_seeds == 10).all()) else 'INCOMPLETE'
    dec = {'status': status, 'units': n_units, 'units_expected': N_UNITS, 'margin_f1': ag.MARGIN, 'P1': p1, 'P2': p2, 'P3': p3,
           'entry_level': entry, 'entry_level_pass_amendment_2': entry_pass,
           'reference_contrast_Q_minus_tuned_rbf_F1_inner_cv': {'verdicts_scale_rule': {k: int(v) for k, v in refc.verdict_scale_rule.str.replace(r' \(.*\)', '', regex=True).value_counts().items()}},
           'beta_1_arm': b1,
           'refit_equal_units': int(cells.seeds_refit_equal.sum()), 'unit_arms': int(cells.n_seeds.sum()),
           'reproduction': {r['column']: {'n_matched': int(r['n_matched']), 'n_equal': int(r['n_equal']), 'max_abs_diff': float(r['max_abs_diff'])}
                            for r in chk.to_dict('records')}}
    with open(os.path.join(out_dir, 'decision.json'), 'w') as f:
        json.dump(dec, f, indent=1, default=jsonable)
        f.write('\n')
    write_readme(out_dir, dec, cells, con)
    print(json.dumps(dec, indent=1, default=jsonable))


def table(cols, rows):
    out = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    out += ['| ' + ' | '.join(str(x) for x in r) + ' |' for r in rows]
    return out


def write_readme(out_dir, dec, cells, con):
    p1, p2, p3, e = dec['P1'], dec['P2'], dec['P3'], dec['entry_level']
    va, vl = p1['verdicts_applies'], p1['verdicts_all']
    L = ['# Proposition 1 at the level of the classifier (post hoc), results', '',
         f'Status: **{dec["status"]}** ({dec["units"]} of {dec["units_expected"]} units). Design and the readings P1 to P3 were fixed in '
         '`RUNBOOK.md` and pushed before any job of this folder. This file is written by `pc_aggregate.py` from the aggregate tables; '
         'each reading below is the runbook sentence for the outcome observed.', '',
         '## What was run', '',
         'The cells of the scale experiment (`results/2026-11_scale_v3`, primary arm: every preprocessing step fitted on the training '
         'rows; three encoders, 11 qubit counts from 20 to the full embedding dimension, seeds 0 to 9, bandwidth rule). The same SVM '
         'was fitted on three kernels built on the same angles: Q, the fidelity kernel of the circuit; G, the Gaussian form of '
         'Proposition 1 (weights 5/4 and 3/4, nothing fitted); I, the isotropic Gaussian with coefficient 3/4 beta^2. It cannot show a '
         'gain or a loss of the quantum kernel against a classical model.', '',
         '## Readings', '']
    if p1['holds']:
        L += [f'- **P1 (primary): holds.** Where the proposition applies, the SVM on its Gaussian form is equivalent to the quantum-kernel '
              f'SVM ({va["EQUIVALENT"]} of {p1["cells_applies"]} cells; test F1, C by inner CV, margin {dec["margin_f1"]}, Holm over the 11 q '
              f'of an encoder). Over all cells: equivalent in {vl["EQUIVALENT"]} of {p1["cells_all"]}, different in {vl["DIFFERENT"]}, '
              f'not settled in {vl["NOT SETTLED"]}. Largest absolute mean difference {p1["largest_abs_mean_diff_applies"]:.4f} F1 where it '
              f'applies and {p1["largest_abs_mean_diff_all"]:.4f} over all cells; the 90 percent intervals over all cells lie within '
              f'[{p1["ci90_lowest_all"]:+.4f}, {p1["ci90_highest_all"]:+.4f}].']
    else:
        L += [f'- **P1 (primary): does not hold in every cell.** Where the proposition applies, the SVM on its Gaussian form is equivalent '
              f'to the quantum-kernel SVM in {va["EQUIVALENT"]} of {p1["cells_applies"]} cells (different in {va["DIFFERENT"]}, not settled in '
              f'{va["NOT SETTLED"]}); over all cells in {vl["EQUIVALENT"]} of {p1["cells_all"]} (different {vl["DIFFERENT"]}, not settled '
              f'{vl["NOT SETTLED"]}). The sentence of the paper is weakened to what was shown.']
    if p1['cells_not_equivalent']:
        L += ['  - Cells that are not equivalent: ' + '; '.join(p1['cells_not_equivalent']) + '.']
    bs = p1['beside']
    L += ['  - Beside it (equivalent of 33): ' + ', '.join(
        f'{"C = 1" if s == "c1" else "inner CV"} {"F1" if mt == "f1" else "AUC"} {bs[f"Q_minus_G_{s}_{mt}"]["all"]["EQUIVALENT"]}'
        for s in SETTINGS for mt in ['f1', 'auc']) + '. Isotropic Gaussian I: ' + ', '.join(
        f'{"C = 1" if s == "c1" else "inner CV"} {"F1" if mt == "f1" else "AUC"} {bs[f"Q_minus_I_{s}_{mt}"]["all"]["EQUIVALENT"]}'
        for s in SETTINGS for mt in ['f1', 'auc']) + '.']
    a, b = p2['share_range_applies'], p2['share_range_all']
    L += [f'- **P2, same predictions: {"holds" if p2["holds_applies"] else "does not hold in every cell"} where the proposition applies.** '
          f'At C = 1 the SVM on G gives the same label as the quantum-kernel SVM for {a[0]:.4f} to {a[1]:.4f} of the test rows where the '
          f'proposition applies ({p2["cells_at_or_above_threshold_applies"]} of {p2["cells_applies"]} cells at or above {p2["threshold"]}) and '
          f'for {b[0]:.4f} to {b[1]:.4f} over all cells ({p2["cells_at_or_above_threshold_all"]} of {p2["cells_all"]}). Pooled: '
          f'{p2["rows_different_applies"]} of {p2["rows_applies"]} test rows differ where it applies (share equal {p2["pooled_share_applies"]:.4f}) '
          f'and {p2["rows_different_all"]} of {p2["rows_all"]} over all cells ({p2["pooled_share_all"]:.4f}). Predictions are identical in '
          f'{p2["units_identical_predictions_applies"]} of {p2["units_applies"]} units where it applies and in '
          f'{p2["units_identical_predictions_all"]} of {p2["units_all"]} over all cells. Lowest share in a single seed: '
          f'{p2["lowest_share_single_seed_all"]:.4f}.',
          f'  - References: the quantum-kernel SVM shares {p2["tuned_rbf_share_range_all"][0]:.4f} to {p2["tuned_rbf_share_range_all"][1]:.4f} '
          f'of its labels with the tuned RBF SVM (pooled {p2["pooled_share_tuned_rbf_all"]:.4f}) and '
          f'{p2["default_rbf_share_range_all"][0]:.4f} to {p2["default_rbf_share_range_all"][1]:.4f} with the default RBF SVM at C = 1 '
          f'(pooled {p2["pooled_share_default_rbf_all"]:.4f}). The share with G is the higher one in {p2["cells_share_above_tuned_rbf_all"]} '
          f'of {p2["cells_all"]} cells against the tuned RBF (at least {p2["fewest_seeds_above_tuned_rbf_in_a_cell"]} of 10 seeds in every '
          f'cell) and in {p2["cells_share_above_default_rbf_all"]} against the default RBF (at least '
          f'{p2["fewest_seeds_above_default_rbf_in_a_cell"]} of 10 seeds).',
          f'  - Isotropic Gaussian I: {p2["isotropic_share_range_all"][0]:.4f} to {p2["isotropic_share_range_all"][1]:.4f} (pooled '
          f'{p2["isotropic_pooled_share_all"]:.4f}). With C by inner CV for both kernels: {p2["with_inner_cv_share_range_all"][0]:.4f} to '
          f'{p2["with_inner_cv_share_range_all"][1]:.4f} (pooled {p2["with_inner_cv_pooled_share_all"]:.4f}); the same C is selected in '
          f'{p2["units_same_C_all"]} of {p2["units_all"]} units. Correlation of the decision values, mean per cell: '
          f'{p2["mean_decision_correlation_range_all"][0]:.5f} to {p2["mean_decision_correlation_range_all"][1]:.5f}.']
    for model in MODELS:
        t = p3[model]
        rho = 'undefined (constant share)' if not np.isfinite(t['spearman_rho']) else f'{t["spearman_rho"]:+.3f} (one-sided p {t["p_one_sided"]:.4f})'
        L += [f'- **P3, trend, {ENC[model]}: {"the agreement grows as the angles shrink" if t["grows"] else "no trend detected"}.** '
              f'Spearman correlation between q and the share of P2: {rho}; share {t["share_at_smallest_q"]:.4f} at 20 qubits and '
              f'{t["share_at_largest_q"]:.4f} at the full dimension.']
    ep = dec.get('entry_level_pass_amendment_2')
    L += ['', '## Reported without a rule', '']
    if ep:
        L += [f'- Entry-level summaries are those of amendment 2 of the runbook (`pc_entry.py`, exponent by direct subtraction; '
              f'{ep["unit_arms"]} of {ep["unit_arms_expected"]} unit arms). Pairs with an exponent below 1e-9 are left out of the two '
              f'ratios: {ep["pairs_left_out"]} pair occurrences in {ep["unit_arms_with_pairs_left_out"]} unit arms '
              f'({"; ".join(ep["units_with_pairs_left_out"]) or "none"}), of which {ep["pairs_with_exponent_exactly_zero"]} have an '
              f'exponent of exactly zero (two training rows with equal features); for these pairs -ln K_Q is at most '
              f'{ep["largest_abs_neglnK_of_a_pair_left_out"]:.3g}. In the first pass the ratios on such a pair were ratios of rounding '
              f'residues (largest relative error {ep["first_pass_largest_rel_err_exponent"]:.4g}, largest constant '
              f'{ep["first_pass_largest_constant"]:.4g}; {ep["unit_arms_where_first_maximum_was_more_than_twice"]} unit arms changed by more '
              f'than a factor of two). The two formulas of the exponent differ by at most '
              f'{ep["largest_exponent_difference_between_formulas"]:.3g}, and the kernel entries by at most '
              f'{ep["largest_kernel_difference_between_formulas"]:.3g}, far below the 8 decimals of the kernels fed to the SVM; the mean '
              f'relative error changed by at most {ep["largest_abs_change_of_mean_rel_err"]:.3g}.']
    L += [f'- Entry level, all training pairs, 10 seeds: mean relative error of the exponent {e["mean_rel_err_exponent_range_applies"][0]:.4g} '
          f'to {e["mean_rel_err_exponent_range_applies"][1]:.4g} where the proposition applies (largest in a single pair '
          f'{e["max_rel_err_exponent_applies"]:.4g}) and {e["mean_rel_err_exponent_range_all"][0]:.4g} to '
          f'{e["mean_rel_err_exponent_range_all"][1]:.4g} over all cells (largest {e["max_rel_err_exponent_all"]:.4g}). Largest measured '
          f'constant |-ln K_Q - Q| / (eta |D|^2): {e["largest_measured_constant_applies"]:.3f} where it applies (bound of the proposition: 5), '
          f'{e["largest_measured_constant_all"]:.3f} over all cells. Largest absolute difference of a kernel entry between Q and G: '
          f'{e["max_abs_dK_G_train_all"]:.4g} (training block), {e["max_abs_dK_G_test_all"]:.4g} (test block). Largest encoded angle of a '
          f'test row: {e["largest_test_angle_applies"]:.3f} where it applies, {e["largest_test_angle_all"]:.3f} over all cells.']
    b1 = dec['beta_1_arm']
    if b1:
        v = b1['verdicts_F1_inner_cv']
        L += [f'- beta = 1 at 20 to 48 qubits (angles not small, the proposition does not apply; {b1["cells"]} cells): share of equal labels at '
              f'C = 1 {b1["share_range"][0]:.4f} to {b1["share_range"][1]:.4f} (pooled {b1["pooled_share"]:.4f}; with the tuned RBF SVM '
              f'{b1["tuned_rbf_share_range"][0]:.4f} to {b1["tuned_rbf_share_range"][1]:.4f}); mean relative error of the exponent '
              f'{b1["mean_rel_err_exponent_range"][0]:.4g} to {b1["mean_rel_err_exponent_range"][1]:.4g}; F1 with inner CV: equivalent in '
              f'{v["EQUIVALENT"]}, different in {v["DIFFERENT"]}, not settled in {v["NOT SETTLED"]} (largest absolute mean difference '
              f'{b1["largest_abs_mean_diff_F1_inner_cv"]:.4f}).']
    rp = dec['reproduction']
    L += ['- Reproduction of the scale experiment (reported, not a filter): ' + '; '.join(
        f'`{k}` equal in {v["n_equal"]} of {v["n_matched"]} unit arms (largest absolute difference {v["max_abs_diff"]:.3g})' for k, v in rp.items()) + '. '
          f'The refit at the selected C reproduces the stored sweep in {dec["refit_equal_units"]} of {dec["unit_arms"]} unit arms '
          '(three kernels each). Verdicts of the reference contrast (quantum minus tuned RBF, F1, inner CV, rule of the scale '
          'experiment): ' + ', '.join(f'{k} {v}' for k, v in dec['reference_contrast_Q_minus_tuned_rbf_F1_inner_cv']['verdicts_scale_rule'].items()) + '.',
          '', '## Per cell, bandwidth rule', '',
          'eta = largest encoded angle of a training row. Shares are means over 10 seeds at C = 1. F1 difference: Q minus G, C by inner CV, '
          'with its 90 percent interval.', '']
    rows = []
    cr = cells[cells.beta_name == RULE]
    pr = con[(con.beta_name == RULE) & (con.contrast == 'Q_minus_G') & (con.setting == 'cv') & (con.metric == 'f1')].set_index(['model', 'q_label'])
    for r in cr.itertuples():
        x = pr.loc[(r.model, r.q_label)]
        rows.append([ENC[r.model], r.q, f'{r.eta_train:.3f}', f'{r.mean_rel_err_exponent:.4g}', f'{r.agree_c1_QG:.4f}', f'{r.agree_c1_QI:.4f}',
                     f'{r.agree_c1_Q_rbfbal:.4f}', f'{r.agree_c1_Q_rbfcv:.4f}', f'{r.seeds_identical_QG_c1}',
                     f'{x.mean_diff:+.4f} [{x.ci90_lo:+.4f}, {x.ci90_hi:+.4f}]', x.verdict])
    L += table(['encoder', 'q', 'eta', 'mean rel. error of the exponent', 'same label, G', 'same label, I', 'same label, default RBF',
                'same label, tuned RBF', 'seeds with identical labels (G)', 'F1 difference Q minus G', 'verdict'], rows)
    L += ['', '## Limits', '',
          '- Post hoc, on the seeds and rows of the scale experiment; one label, the one-repetition circuit, the bandwidth rule.',
          '- Equal classifiers on these rows do not extend the proposition, which stays a statement about kernel entries.',
          '- Test rows can lie outside the unit range under training-only rescaling.',
          '- No advantage claim follows from any outcome.', '',
          '## Files', '',
          '`RUNBOOK.md` (design and readings, pushed first), `pc_run.py`, `pc_aggregate.py`, `pc_job.sbatch`, `pc_unit.sbatch`, '
          '`pc_agg.sbatch`, `pc_entry.py`, `pc_entry.sbatch`, `decision.json`, `per_seed.csv`, `contrasts.csv`, `cells.csv`, `trend.csv`, `entry_level.csv`, `repro_check.csv`, `REPRODUCE.md`, '
          '`jobs_submitted.txt`, `checksums.md5`, `parts_checksums.md5`. Part files and logs stay on the cluster. No kernel, feature, '
          'label, score, prediction or row identifier is stored; disagreements between classifiers are counts per unit.']
    with open(os.path.join(out_dir, 'README.md'), 'w') as f:
        f.write('\n'.join(L) + '\n')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--parts', default=os.path.join(HERE, 'parts'))
    ap.add_argument('--out', default=HERE)
    ap.add_argument('--entry', default=os.path.join(HERE, 'entry'))
    a = ap.parse_args()
    main(a.parts, a.out, a.entry)
