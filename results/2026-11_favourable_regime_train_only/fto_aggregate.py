#!/usr/bin/env python
"""
fto_aggregate.py -- results/2026-11_favourable_regime_train_only: statistics and rule of RUNBOOK.md.

  python fto_aggregate.py [--parts parts] [--out .]

parts/*.csv of this folder (MinMax fitted on the training rows) and the stored parts of
results/2026-11_favourable_regime for the same map (MinMax fitted on training plus test rows) ->
per_seed.csv, contrasts.csv, variant_comparison.csv, by_q.csv, units.csv, decision.json, README.md.
Per-seed aggregates only; no per-row data is read or written.  No git.
"""
import argparse
import glob
import itertools
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
STORED = os.path.join(REPO, 'results', '2026-11_favourable_regime')
VARIANT = 'bsp_r2'
MODELS = ['medsiglip-448-v2', 'rad-dino']
NAME = {'medsiglip-448-v2': 'MedSigLIP', 'rad-dino': 'RAD-DINO'}
QS = [4, 6, 8, 11, 16]
SEEDSETS = {'s0-9': range(0, 10), 's10-19': range(10, 20), 's0-19': range(0, 20)}
COMPARATORS = {'rbf_tuned': 'pca_svm_rbf', 'lin_tuned': 'lin_tuned', 'bestpooled': 'bestpooled'}
FAMILY = 12          # size of the Holm family of the original analysis (12 feature maps)
ALPHA = 0.05
FLOOR = 0.5          # T2: share of the stored transductive lead that must remain


def sign_sums(d):
    if len(d) == 0:
        return np.zeros(1)
    return np.array(list(itertools.product([-1.0, 1.0], repeat=len(d)))) @ d


def signflip_two_sided(d):
    """Exact paired sign-flip test on the mean of d (all 2^n assignments, meet in the middle); the statistic and the
    tolerance of results/2026-11_favourable_regime/fv_aggregate.py."""
    d = np.asarray(d, float)
    n = len(d)
    if n == 0:
        return np.nan
    h = n // 2
    S = (sign_sums(d[:h])[:, None] + sign_sums(d[h:])[None, :]) / n
    return float(np.mean(np.abs(S) >= abs(d.mean()) - 1e-12))


def load(parts):
    files = sorted(glob.glob(os.path.join(parts, f'*_{VARIANT}_q*_s*.csv')))
    if not files:
        return pd.DataFrame()
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    return df.sort_values(['model', 'q', 'seed', 'label']).reset_index(drop=True)


def seed_level(df, model, prefix, seeds, units=None):
    """D(e, X, s): mean over the valid q of [q_tuned minus comparator] test accuracy, one value per seed.
    units: if given, only these (q, seed) units enter (used to pair the two variants on the same units)."""
    sub = df[(df.label == 'huang') & (df.model == model) & (df.degenerate == 0) & df.seed.isin(list(seeds))]
    if units is not None:
        sub = sub[[(q, s_) in units for q, s_ in zip(sub.q, sub.seed)]]
    qa, ca = sub['q_tuned_acc'].astype(float), sub[f'{prefix}_acc'].astype(float)
    return (qa - ca).groupby(sub.seed).mean(), qa.groupby(sub.seed).mean(), ca.groupby(sub.seed).mean(), len(sub)


def valid_units(df, model):
    g = df[(df.label == 'huang') & (df.model == model) & (df.degenerate == 0)]
    return set(zip(g.q, g.seed))


def contrast_rows(df, prep):
    rows = []
    for ss, seeds in SEEDSETS.items():
        for m in MODELS:
            for cname, prefix in COMPARATORS.items():
                d, qa, ca, n_units = seed_level(df, m, prefix, seeds)
                p = signflip_two_sided(d.values)
                p_adj = min(1.0, FAMILY * p) if not np.isnan(p) else np.nan
                rows.append({'prep': prep, 'seedset': ss, 'model': m, 'comparator': cname, 'n_seeds': len(d),
                             'n_units': n_units, 'mean_quantum': float(qa.mean()), 'mean_comparator': float(ca.mean()),
                             'delta_mean': float(d.mean()), 'delta_sd': float(d.std(ddof=1)) if len(d) > 1 else np.nan,
                             'wins': int((d > 0).sum()), 'ties': int((d == 0).sum()), 'losses': int((d < 0).sum()),
                             'p_two_sided': p, 'p_adjusted_family_12': p_adj,
                             'reading': ('ahead' if d.mean() > 0 else 'behind') if (p_adj < ALPHA) else 'not separated'})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parts', default=os.path.join(HERE, 'parts'))
    ap.add_argument('--out', default=HERE)
    a = ap.parse_args()
    new, old = load(a.parts), load(os.path.join(STORED, 'parts'))
    if new.empty:
        raise SystemExit(f'no parts in {a.parts}')
    new.to_csv(os.path.join(a.out, 'per_seed.csv'), index=False)
    key = ['model', 'q', 'seed']
    have = set(map(tuple, new[new.label == 'huang'][key].values.tolist()))
    missing = [f'{m}/q{q}/s{s}' for m in MODELS for q in QS for s in range(20) if (m, q, s) not in have]
    complete = not missing
    print(f'units present: {len(have)} of {len(MODELS) * len(QS) * 20}; missing {len(missing)}')

    con = pd.DataFrame(contrast_rows(new, 'train_only') + contrast_rows(old, 'transductive'))
    con.to_csv(os.path.join(a.out, 'contrasts.csv'), index=False)

    # the stored transductive contrasts, recomputed here, against map_level.csv of the original folder
    ml = pd.read_csv(os.path.join(STORED, 'map_level.csv'))
    ml = ml[(ml.variant == VARIANT) & (ml.label == 'huang') & (ml.quantum_arm == 'q_tuned') & (ml.metric == 'acc')]
    worst = 0.0
    n_checked = 0
    for _, r in con[con.prep == 'transductive'].iterrows():
        s = ml[(ml.seedset == r.seedset) & (ml.model == r.model) & (ml.comparator == r.comparator)]
        if len(s) == 1:
            n_checked += 1
            worst = max(worst, abs(float(s.delta_mean.iloc[0]) - r.delta_mean), abs(float(s.p_two_sided.iloc[0]) - r.p_two_sided))
    print(f'stored contrasts recomputed: {n_checked} rows, largest absolute difference {worst:.1e}')

    # paired comparison of the two variants, seed by seed
    vc = []
    for ss, seeds in SEEDSETS.items():
        for m in MODELS:
            for cname, prefix in COMPARATORS.items():
                both = valid_units(new, m) & valid_units(old, m)
                dn = seed_level(new, m, prefix, seeds, both)[0]
                do = seed_level(old, m, prefix, seeds, both)[0]
                common = sorted(set(dn.index) & set(do.index))
                diff = dn.loc[common].values - do.loc[common].values
                vc.append({'seedset': ss, 'model': m, 'comparator': cname, 'n_seeds': len(common),
                           'lead_train_only': float(dn.loc[common].mean()) if common else np.nan,
                           'lead_transductive': float(do.loc[common].mean()) if common else np.nan,
                           'difference_mean': float(diff.mean()) if common else np.nan,
                           'difference_min': float(diff.min()) if common else np.nan,
                           'difference_max': float(diff.max()) if common else np.nan,
                           'p_two_sided_difference': signflip_two_sided(diff),
                           'ratio_train_only_to_transductive': float(dn.loc[common].mean() / do.loc[common].mean()) if common else np.nan})
    vc = pd.DataFrame(vc)
    vc.to_csv(os.path.join(a.out, 'variant_comparison.csv'), index=False)

    # lead by q over the 20 seeds, both variants
    bq = []
    for prep, df in [('train_only', new), ('transductive', old)]:
        sub = df[(df.label == 'huang') & (df.degenerate == 0)]
        for m in MODELS:
            for q in QS:
                g = sub[(sub.model == m) & (sub.q == q)]
                row = {'prep': prep, 'model': m, 'q': q, 'n_seeds': int(g.seed.nunique()), 'q_tuned_acc': float(g['q_tuned_acc'].mean())}
                for cname, prefix in COMPARATORS.items():
                    row[f'lead_over_{cname}'] = float((g['q_tuned_acc'] - g[f'{prefix}_acc']).mean())
                bq.append(row)
    pd.DataFrame(bq).to_csv(os.path.join(a.out, 'by_q.csv'), index=False)

    # unit-level aggregates of the new run
    h = new[new.label == 'huang']
    un = []
    for m in MODELS:
        g = h[h.model == m]
        gv = g[g.degenerate == 0]
        go = old[(old.label == 'huang') & (old.model == m)]
        mg = gv.merge(go[go.degenerate == 0], on=['q', 'seed'], suffixes=('', '_stored'))
        same = np.ones(len(mg), bool)
        for c in ['q_tuned_acc', 'pca_svm_rbf_acc', 'lin_tuned_acc', 'bestpooled_acc', 'pos_frac_train']:
            same &= np.abs(mg[c].astype(float).values - mg[c + '_stored'].astype(float).values) < 1e-12
        inside = mg.test_rows_outside_range.values == 0
        eqc = {c: np.abs(mg[c].astype(float).values - mg[c + '_stored'].astype(float).values) < 1e-12
               for c in ['q_tuned_acc', 'pca_svm_rbf_acc', 'lin_tuned_acc', 'bestpooled_acc']}
        kern = eqc['q_tuned_acc'] & eqc['pca_svm_rbf_acc'] & eqc['lin_tuned_acc']
        un.append({'model': m, 'units': len(g), 'degenerate': int(g.degenerate.sum()),
                   'units_with_no_test_row_outside_range': int(inside.sum()),
                   'units_with_scores_equal_to_stored': int(same.sum()),
                   'units_inside_range_with_scores_equal_to_stored': int((same & inside).sum()),
                   'units_inside_range_kernel_arms_equal_to_stored': int((kern & inside).sum()),
                   'units_inside_range_best_classical_equal_to_stored': int((eqc['bestpooled_acc'] & inside).sum()),
                   'pos_frac_train_mean': float(g.pos_frac_train.mean()),
                   'pos_frac_train_mean_transductive': float(go.pos_frac_train.mean()),
                   'q_tuned_C_at_edge_share': float(gv['q_tuned_C_at_edge'].mean()),
                   'units_with_a_test_row_outside_range': int((g.test_rows_outside_range > 0).sum()),
                   'test_rows_outside_range_mean': float(g.test_rows_outside_range.mean()),
                   'test_rows_outside_range_max': int(g.test_rows_outside_range.max()),
                   'n_test_mean': float(g.n_test.mean()),
                   'max_abs_test_angle_max': float(g.max_abs_test_angle.max()),
                   'max_abs_test_angle_median': float(g.max_abs_test_angle.median()),
                   'bestpooled_pick_most_frequent': gv['bestpooled_pick'].value_counts().index[0],
                   'bestpooled_pick_most_frequent_units': int(gv['bestpooled_pick'].value_counts().iloc[0])})
    un = pd.DataFrame(un)
    un.to_csv(os.path.join(a.out, 'units.csv'), index=False)

    # the rule
    def row(prep, ss, m, c):
        return con[(con.prep == prep) & (con.seedset == ss) & (con.model == m) & (con.comparator == c)].iloc[0]
    t1_cells = {f'{m}/{c}': bool(row('train_only', 's0-9', m, c).delta_mean > 0 and row('train_only', 's0-9', m, c).p_adjusted_family_12 < ALPHA)
                for m in MODELS for c in COMPARATORS}
    t1_second = {f'{m}/{c}': bool(row('train_only', 's10-19', m, c).delta_mean > 0 and row('train_only', 's10-19', m, c).p_adjusted_family_12 < ALPHA)
                 for m in MODELS for c in COMPARATORS}
    ratio = {m: float(row('train_only', 's0-19', m, 'bestpooled').delta_mean / row('transductive', 's0-19', m, 'bestpooled').delta_mean) for m in MODELS}
    T1, T2 = all(t1_cells.values()), all(v >= FLOOR for v in ratio.values())
    outcome = ('T1 and T2 hold' if T1 and T2 else 'T1 holds, T2 fails' if T1 else 'T1 fails') if complete else 'incomplete'
    dec = {'complete': complete, 'units_present': len(have), 'units_expected': len(MODELS) * len(QS) * 20, 'missing': missing[:20],
           'T1_lead_holds_seeds_0_9': T1 if complete else None, 'T1_cells': t1_cells,
           'same_check_seeds_10_19': all(t1_second.values()) if complete else None, 'seeds_10_19_cells': t1_second,
           'T2_size_holds': T2 if complete else None, 'ratio_to_transductive_lead_20_seeds': ratio, 'floor': FLOOR,
           'outcome': outcome, 'family_size_for_adjustment': FAMILY,
           'stored_contrasts_recomputed_rows': n_checked, 'stored_contrasts_largest_abs_difference': worst}
    json.dump(dec, open(os.path.join(a.out, 'decision.json'), 'w'), indent=2)
    print('outcome:', outcome)

    # README
    def pts(x):
        return f'{100 * x:+.2f}'
    L = ['# Engineered-label lead with the MinMax step fitted on the training rows only (post hoc sensitivity)', '',
         'Written by `fto_aggregate.py` from the aggregates of this folder. Design, statistics and rule: `RUNBOOK.md`, committed and',
         'pushed before the first job. **This run is post hoc**: it was specified after the original analysis and its controls were',
         'finished, in answer to an external review of the paper. It is a sensitivity analysis of a known result.', '',
         '## Status', '',
         f'{len(have)} of {len(MODELS) * len(QS) * 20} units (`bsp_r2`, 2 encoders, 5 values of q, seeds 0 to 19). '
         f'Degenerate labels: {int(h.degenerate.sum())}. {"Complete." if complete else "NOT complete: " + ", ".join(missing[:10])}', '',
         '## What was changed', '',
         'One line: the MinMax scaler to [-1, 1] is fitted on the training rows only and applied to the test rows without clipping.',
         'The engineered label is rebuilt from the kernels of the new features. Everything else is the stored code of the original',
         'analysis (`results/2026-11_favourable_regime/fv_run.py::run_seed`, imported unchanged), with its original grids.', '',
         '## Outcome by the rule', '',
         f'**{outcome}.**', '',
         f'- T1 (seeds 0 to 9, adjusted p below 0.05 against the tuned RBF SVM, the tuned linear SVM and the best of ten classical candidates, both encoders): '
         f'{"holds" if T1 else "fails"} ({sum(t1_cells.values())} of {len(t1_cells)} contrasts ahead). The same check on seeds 10 to 19: '
         f'{sum(t1_second.values())} of {len(t1_second)} ahead.',
         '- T2 (lead over the best classical candidate, 20 seeds, at least half of the stored transductive lead): '
         f'{"holds" if T2 else "fails"} (ratio ' + ', '.join(f'{NAME[m]} {ratio[m]:.2f}' for m in MODELS) + ').', '',
         '## Lead of the quantum SVM, accuracy points (mean of the seed-level difference, five q)', '',
         '| encoder | comparator | seeds | training-only | wins | adjusted p | transductive (stored) | difference | range of the difference over seeds |',
         '|---|---|---|---|---|---|---|---|---|']
    for m in MODELS:
        for c in COMPARATORS:
            for ss in SEEDSETS:
                rn, ro = row('train_only', ss, m, c), row('transductive', ss, m, c)
                v = vc[(vc.seedset == ss) & (vc.model == m) & (vc.comparator == c)].iloc[0]
                L.append(f'| {NAME[m]} | {c} | {ss[1:]} | {pts(rn.delta_mean)} | {rn.wins} of {rn.n_seeds} | {rn.p_adjusted_family_12:.4f} | {pts(ro.delta_mean)} | '
                         f'{pts(v.difference_mean)} | {pts(v.difference_min)} to {pts(v.difference_max)} |')
    L += ['', 'Adjusted p: the exact two-sided sign-flip p multiplied by 12, the size of the Holm family of the original analysis (one map of',
          'the 12 is rerun here). For the 20 seeds together the p is given for information; the rule reads seeds 0 to 9.', '',
          '## Units', '',
          '| encoder | units | degenerate | share of class 1 in training (here / stored) | tuned C at a grid edge | units with a test row outside [-1, 1] | test rows outside, mean per unit (of about 237) | largest absolute test angle |',
          '|---|---|---|---|---|---|---|---|']
    for _, r in un.iterrows():
        L.append(f'| {NAME[r.model]} | {r.units} | {r.degenerate} | {r.pos_frac_train_mean:.3f} / {r.pos_frac_train_mean_transductive:.3f} | {r.q_tuned_C_at_edge_share:.3f} | '
                 f'{r.units_with_a_test_row_outside_range} | {r.test_rows_outside_range_mean:.1f} | {r.max_abs_test_angle_max:.3f} |')
    L += ['', 'When no test row lies outside the range of the training rows, the two variants give the same features. That is the case in '
          + ' and '.join(f'{int(r.units_with_no_test_row_outside_range)} of {int(r.units)} units ({NAME[r.model]})' for _, r in un.iterrows())
          + '. In these units the test accuracies of the quantum SVM, the tuned RBF SVM and the tuned linear SVM equal the stored ones in '
          + ' and '.join(f'{int(r.units_inside_range_kernel_arms_equal_to_stored)}' for _, r in un.iterrows())
          + ' units, and the accuracy of the best classical candidate in '
          + ' and '.join(f'{int(r.units_inside_range_best_classical_equal_to_stored)}' for _, r in un.iterrows())
          + ' (the tree models and the perceptron are not deterministic across nodes).']
    L += ['', f'Check of the stored statistics: the transductive contrasts recomputed here from the stored part files equal `map_level.csv` of the original folder '
          f'in {n_checked} of {n_checked} rows (largest absolute difference {worst:.1e}).', '',
          '## What this run does not show', '',
          '- The post hoc comparator controls (wider SVM grids, kernel ridge, the widened perceptron) were not repeated with the training-only step.',
          '  The comparison here is the original analysis under the two variants.',
          '- One feature map, one cohort, engineered labels. The label is constructed from the quantum kernel geometry and is not a clinical task.',
          '', '## Files', '',
          '`parts/` one CSV of per-seed aggregates per unit; `per_seed.csv` all of them; `contrasts.csv` the contrasts of both variants; `variant_comparison.csv`',
          'the paired comparison of the variants; `by_q.csv` the lead by qubit count; `units.csv` unit-level aggregates; `decision.json` the rule; `REPRODUCE.md`; `checksums.md5`.', '']
    open(os.path.join(a.out, 'README.md'), 'w').write('\n'.join(L))
    print('wrote README.md')


if __name__ == '__main__':
    main()
