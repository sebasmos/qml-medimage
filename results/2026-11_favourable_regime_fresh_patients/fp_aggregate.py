#!/usr/bin/env python
"""
fp_aggregate.py -- results/2026-11_favourable_regime_fresh_patients: statistics, rule and outcome of RUNBOOK.md.

  python fp_aggregate.py [--parts /orcd/pool/005/sebasmos/qfx_controls/fresh_patients/parts] [--out .]
  python fp_aggregate.py --smoke DIR --out .       the smoke test: units built from stored subsets against the stored tables

Reads: parts/unit/*_d<draw>.csv (one row of aggregates per unit, written by fp_run.py), fresh_pool_counts.json
(fp_draws.py) and, for the reference range and the ratios, the tracked combined table of the SVM folder (read only).
Writes per_unit.csv, per_draw.csv, contrasts.csv, by_q.csv, reference_range.csv, picks.csv, fits.csv, decision.json;
with --smoke, smoke_reproduction.csv.  No per-row data.  No git.
"""
import argparse
import glob
import importlib.util
import itertools
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
WG = os.path.join(RES, '2026-11_favourable_regime_widegrid')
WG2 = os.path.join(RES, '2026-11_favourable_regime_widegrid2')
CMP = os.path.join(RES, '2026-11_favourable_regime_comparators')
MLP = os.path.join(RES, '2026-11_favourable_regime_comparators_mlp')
SVC = os.path.join(RES, '2026-11_favourable_regime_svm_converged')
PARTS = '/orcd/pool/005/sebasmos/qfx_controls/fresh_patients/parts'


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


wga = _load('wg_aggregate', os.path.join(WG, 'wg_aggregate.py'))     # exact sign-flip test of the earlier runs
MODELS = ['medsiglip-448-v2', 'rad-dino']
QS = [4, 6, 8, 11, 16]
ALPHA, N_ENC, FAMILY_STORED = 0.05, 2, 12
TOL = 1e-12
CAND = [('pca:logreg', 'k4_pca_logreg'), ('pca:svm_rbf', 'rbf_cap'), ('pca:rf', 'pca_rf'), ('pca:hgb', 'pca_hgb'), ('pca:mlp', 'pca_mlp'),
        ('full:logreg', 'k4_full_logreg'), ('full:svm_rbf', 'k4_full_rbf'), ('full:rf', 'full_rf'), ('full:hgb', 'full_hgb'), ('full:mlp', 'full_mlp'),
        ('pca:krr_rbf', 'krr_rbf'), ('pca:mlp_stage_grids', 'pca_mlpw'), ('pca:hgb_retuned', 'pca_hgb_rt'), ('full:mlp_stage_grids', 'full_mlpw'),
        ('full:hgb_retuned', 'full_hgb_rt'), ('pca:svm_rbf_no_cap', 'rbf_A'), ('pca:svm_linear_no_cap', 'lin_A')]


def test(d):
    d = np.asarray(d, float)
    p = float(wga.signflip_two_sided(d))
    return {'n_draws': len(d), 'lead_mean': float(d.mean()), 'lead_sd_over_draws': float(d.std(ddof=1)), 'lead_min': float(d.min()), 'lead_max': float(d.max()),
            'draws_ahead': int((d > TOL).sum()), 'draws_tied': int((np.abs(d) <= TOL).sum()), 'draws_behind': int((d < -TOL).sum()),
            'p_two_sided': p, 'smallest_attainable_p': 2.0 / 2 ** len(d)}


def smoke(a):
    """Units built by fp_run.py from stored subsets against the stored tables of the earlier folders."""
    files = sorted(glob.glob(os.path.join(a.smoke, 'unit', '*_s*.csv')))
    u = pd.concat([pd.read_csv(f, float_precision='round_trip') for f in files], ignore_index=True)
    w2 = pd.read_csv(os.path.join(WG2, 'per_seed.csv'), float_precision='round_trip')
    cm = pd.read_csv(os.path.join(CMP, 'per_seed.csv'), float_precision='round_trip')
    sv = pd.read_csv(os.path.join(SVC, 'per_seed.csv'), float_precision='round_trip')
    rows = []
    for _, r in u.iterrows():
        key = lambda t: t[(t.model == r.model) & (t.q == r.q) & (t.seed == r.draw_or_seed)].iloc[0]
        s2, sc, ss = key(w2), key(cm), key(sv)
        last = int(r.pca_mlpw_last_stage)
        mk = pd.read_csv(os.path.join(MLP, 'parts', 'unit', f'{r.model}_bsp_r2_q{r.q}_s{r.draw_or_seed}_k{last}.csv'), float_precision='round_trip').iloc[0]
        mf = pd.read_csv(os.path.join(MLP, 'parts', 'unit', f'{r.model}_bsp_r2_q{r.q}_s{r.draw_or_seed}_k1.csv'), float_precision='round_trip').iloc[0]
        pairs = [('class share, training rows', r.pos_frac_train, s2.pos_frac_train, None, None),
                 ('quantum SVM, stored cap', r.q_cap_cv_acc, s2.k5_q_cv_acc, r.q_cap_acc, s2.k5_q_acc),
                 ('RBF SVM, stored cap', r.rbf_cap_cv_acc, s2.k5_rbf_cv_acc, r.rbf_cap_acc, s2.k5_rbf_acc),
                 ('linear SVM, stored cap', r.lin_cap_cv_acc, s2.k5_lin_cv_acc, r.lin_cap_acc, s2.k5_lin_acc),
                 ('quantum SVM, no cap (SVM folder)', r.q_A_cv_acc, ss.q_A_cv_acc, r.q_A_acc, ss.q_A_acc),
                 ('RBF SVM, no cap (SVM folder)', r.rbf_A_cv_acc, ss.rbf_A_cv_acc, r.rbf_A_acc, ss.rbf_A_acc),
                 ('linear SVM, no cap (SVM folder)', r.lin_A_cv_acc, ss.lin_A_cv_acc, r.lin_A_acc, ss.lin_A_acc),
                 ('logistic regression, reduced features', r.k4_pca_logreg_cv_acc, s2.k5_pca_logreg_cv_acc, r.k4_pca_logreg_acc, s2.k5_pca_logreg_acc),
                 ('logistic regression, full embedding', r.k4_full_logreg_cv_acc, s2.k5_full_logreg_cv_acc, r.k4_full_logreg_acc, s2.k5_full_logreg_acc),
                 ('RBF SVM, full embedding', r.k4_full_rbf_cv_acc, s2.k5_full_rbf_cv_acc, r.k4_full_rbf_acc, s2.k5_full_rbf_acc)] + \
                [(f'{c} of the original run, {fs} features', r[f'{fs}_{c}_cv_acc'], s2[f'stored_{fs}_{c}_cv_acc'], r[f'{fs}_{c}_acc'], s2[f'stored_{fs}_{c}_acc'])
                 for fs in ['pca', 'full'] for c in ['rf', 'hgb', 'mlp']] + \
                [('RBF kernel ridge', r.krr_rbf_cv_acc, sc.krr_rbf_cv_acc, r.krr_rbf_acc, sc.krr_rbf_acc),
                 ('retuned gradient boosting, reduced features', r.pca_hgb_rt_cv_acc, sc.pca_hgb_rt_cv_acc, r.pca_hgb_rt_acc, sc.pca_hgb_rt_acc),
                 ('retuned gradient boosting, full embedding', r.full_hgb_rt_cv_acc, sc.full_hgb_rt_cv_acc, r.full_hgb_rt_acc, sc.full_hgb_rt_acc),
                 (f'perceptron on the stage grids 0 to {last}, reduced features', r.pca_mlpw_cv_acc, mk.pca_cv_acc, r.pca_mlpw_acc, mk.pca_acc),
                 ('perceptron on the stage grids 0 to 1, full embedding', r.full_mlpw_cv_acc, mf.full_cv_acc, r.full_mlpw_acc, mf.full_acc)]
        for name, c1, c0, t1, t0 in pairs:
            rows.append({'unit': f'{r.model} q{r.q} s{r.draw_or_seed}', 'quantity': name, 'absdiff_cv_acc': abs(float(c1) - float(c0)),
                         'absdiff_test_acc': abs(float(t1) - float(t0)) if t1 is not None else np.nan})
    d = pd.DataFrame(rows)
    out = d.groupby('quantity', sort=False).agg(n_units=('unit', 'size'), cv_equal_1e12=('absdiff_cv_acc', lambda x: int((x < 1e-12).sum())),
                                                 cv_max_abs_diff=('absdiff_cv_acc', 'max'), test_equal_1e12=('absdiff_test_acc', lambda x: int((x < 1e-12).sum())),
                                                 test_max_abs_diff=('absdiff_test_acc', 'max')).reset_index()
    out.to_csv(os.path.join(a.out, 'smoke_reproduction.csv'), index=False)
    print(out.to_string(index=False))
    print('units of the smoke test:', sorted(d.unit.unique()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parts', default=PARTS)
    ap.add_argument('--smoke', default=None)
    ap.add_argument('--out', default=HERE)
    a = ap.parse_args()
    if a.smoke:
        smoke(a)
        return
    counts = json.load(open(os.path.join(a.out, 'fresh_pool_counts.json')))
    n_draws = int(counts['draws_used'])
    files = sorted(glob.glob(os.path.join(a.parts, 'unit', '*_d*.csv')))
    df = pd.concat([pd.read_csv(f, float_precision='round_trip') for f in files], ignore_index=True)
    assert set(df.source) == {'draw'} and not df.duplicated(['model', 'q', 'draw_or_seed']).any()
    expected = len(MODELS) * len(QS) * n_draws
    complete = bool(len(df) == expected)
    df = df.rename(columns={'draw_or_seed': 'draw'}).sort_values(['model', 'q', 'draw']).reset_index(drop=True)
    n_deg = int(df.degenerate.sum())
    ok = df[df.degenerate == 0].copy()
    # the best classical model again, from the candidate columns (first maximum in the order of CAND)
    cv = np.column_stack([ok[p + '_cv_acc'].to_numpy(float) for _, p in CAND])
    j = np.argmax(cv, axis=1)
    acc = np.column_stack([ok[p + '_acc'].to_numpy(float) for _, p in CAND])
    assert ([CAND[i][0] for i in j] == ok.best_pick.tolist()) and np.allclose(acc[np.arange(len(ok)), j], ok.best_acc, atol=TOL, rtol=0)
    front = ['model', 'variant', 'q', 'draw', 'seed_used', 'n_train', 'n_test', 'pos_frac_train', 'pos_frac_test', 'degenerate', 'q_nc_acc', 'q_nc_cv_acc', 'best_pick',
             'best_cv_acc', 'best_acc', 'lead']
    rest = [c for c in df.columns if c not in front and not c.endswith('_host') and c not in ('source', 'host_build', 'code_md5', 'svm_host')]
    df[front + rest].to_csv(os.path.join(a.out, 'per_unit.csv'), index=False)
    full_draws = [d for d in range(n_draws) if all(len(ok[(ok.model == m) & (ok.draw == d)]) == len(QS) for m in MODELS)]

    # ---- per draw: D = mean over the five q of the lead
    pdr = ok[ok.draw.isin(full_draws)].groupby(['model', 'draw']).agg(lead=('lead', 'mean'), q_nc_acc=('q_nc_acc', 'mean'), best_acc=('best_acc', 'mean')).reset_index()
    pdr.to_csv(os.path.join(a.out, 'per_draw.csv'), index=False)

    # ---- stored reference: per-seed leads after all controls (combined table of the SVM folder)
    cs = pd.read_csv(os.path.join(SVC, 'combined_per_seed.csv'), float_precision='round_trip')
    cs['lead'] = cs.q_A_acc - cs.best_all_acc
    stored_seed = {m: cs[cs.model == m].groupby('seed').lead.mean().to_numpy() for m in MODELS}
    comb = json.load(open(os.path.join(SVC, 'combined.json')))
    stored20 = {m: float(comb['lead_20_seeds'][m]) for m in MODELS}
    assert all(abs(stored_seed[m].mean() - stored20[m]) < 1e-12 for m in MODELS)

    con, ref = [], []
    for m in MODELS:
        d = pdr[pdr.model == m].sort_values('draw').lead.to_numpy()
        r = test(d)
        nd = len(d)
        means = np.array([stored_seed[m][list(c)].mean() for c in itertools.combinations(range(20), nd)])
        lo, hi = float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))
        pos = 'below' if r['lead_mean'] < lo else 'above' if r['lead_mean'] > hi else 'inside'
        p_adj = float(min(1.0, N_ENC * r['p_two_sided']))
        reading = 'ahead' if (r['lead_mean'] > 0 and p_adj < ALPHA) else 'behind' if (r['lead_mean'] < 0 and p_adj < ALPHA) else 'tie'
        con.append({'model': m, 'quantum_arm': 'quantum SVM, no cap', 'comparator': f'best classical model of {len(CAND)} candidates', **r,
                    'p_adjusted_two_encoders': p_adj, 'smallest_attainable_adjusted_p': float(N_ENC * r['smallest_attainable_p']), 'reading': reading,
                    'p_times_12_as_in_the_stored_tables': float(min(1.0, FAMILY_STORED * r['p_two_sided'])),
                    'smallest_attainable_p_times_12': float(min(1.0, FAMILY_STORED * r['smallest_attainable_p'])),
                    'quantum_svm_test_acc_mean': float(pdr[pdr.model == m].q_nc_acc.mean()), 'best_classical_test_acc_mean': float(pdr[pdr.model == m].best_acc.mean()),
                    'stored_lead_20_seeds_after_all_controls': stored20[m], 'ratio_to_the_stored_lead': r['lead_mean'] / stored20[m],
                    'stored_range_low': lo, 'stored_range_high': hi, 'position_in_the_stored_range': pos})
        ref.append({'model': m, 'draws': nd, 'subsets_of_the_20_stored_seeds': int(len(means)), 'stored_lead_20_seeds': stored20[m],
                    'stored_seed_lead_min': float(stored_seed[m].min()), 'stored_seed_lead_max': float(stored_seed[m].max()),
                    'mean_of_n_stored_seeds_2.5_percent': lo, 'mean_of_n_stored_seeds_97.5_percent': hi, 'fresh_lead_mean': r['lead_mean'], 'position': pos})
    con, ref = pd.DataFrame(con), pd.DataFrame(ref)
    con.to_csv(os.path.join(a.out, 'contrasts.csv'), index=False)
    ref.to_csv(os.path.join(a.out, 'reference_range.csv'), index=False)

    # ---- by qubit count (descriptive, unadjusted p)
    stored_q = comb['lead_by_qubit_count']
    bq = []
    for m in MODELS:
        for q in QS:
            g = ok[(ok.model == m) & (ok.q == q) & ok.draw.isin(full_draws)].sort_values('draw')
            r = test(g.lead.to_numpy())
            bq.append({'model': m, 'q': q, 'quantum_svm_test_acc': float(g.q_nc_acc.mean()), 'best_classical_test_acc': float(g.best_acc.mean()), **r,
                       'stored_lead_20_seeds_after_all_controls': float(stored_q[m][str(q)])})
    bq = pd.DataFrame(bq)
    bq.to_csv(os.path.join(a.out, 'by_q.csv'), index=False)

    # ---- which candidate is the best classical model; fits
    pk = []
    for scope, g in [('both encoders', ok)] + [(m, ok[ok.model == m]) for m in MODELS]:
        for name, _ in CAND:
            pk.append({'scope': scope, 'candidate': name, 'n_units': int(len(g)), 'picked': int((g.best_pick == name).sum())})
    pd.DataFrame(pk).to_csv(os.path.join(a.out, 'picks.csv'), index=False)
    ft = []
    for scope, g in [('both encoders', ok)] + [(m, ok[ok.model == m]) for m in MODELS]:
        ft.append({'scope': scope, 'n_units': int(len(g)),
                   **{f'{arm}_cv_fits': int(g[f'{arm}_n_cv_fits'].sum()) for arm in ['q', 'rbf', 'lin']},
                   **{f'{arm}_cv_fits_at_the_stored_cap': int(g[f'{arm}_cap_n_cv_hit'].sum()) for arm in ['q', 'rbf', 'lin']},
                   **{f'{arm}_cv_fits_with_no_cap_not_ended': int(g[f'{arm}_nocap_n_cv_not_ended'].sum()) for arm in ['q', 'rbf', 'lin']},
                   **{f'{arm}_scored_fits_ended_with_no_cap': int(g[f'{arm}_A_refit_ended_without_cap'].sum()) for arm in ['q', 'rbf', 'lin']},
                   'longest_fit_with_no_cap_seconds': float(g.rbf_nocap_max_sec.max()), 'largest_iteration_count_with_no_cap': int(g.rbf_nocap_max_iter.max()),
                   'svm_fits_failed': int(g.n_fits_failed.sum()),
                   'perceptron_reduced_points_in_the_selection': int(g.pca_mlpw_n_pool.max()), 'perceptron_full_points_in_the_selection': int(g.full_mlpw_n_pool.max()),
                   'perceptron_cv_fits_at_the_epoch_limit': int(g.pca_mlpw_cv_fits_at_limit.sum() + g.full_mlpw_cv_fits_at_limit.sum()),
                   'perceptron_cv_fits_failed': int(g.pca_mlpw_n_cv_fits_failed.sum() + g.full_mlpw_n_cv_fits_failed.sum()),
                   'perceptron_reduced_pick_at_the_largest_networks': int(g.pca_mlpw_net.isin(['1024-512', '512-256-128']).sum()),
                   'perceptron_reduced_pick_at_patience_400': int((g.pca_mlpw_pat == 400).sum()),
                   'class_share_training_min': float(g.pos_frac_train.min()), 'class_share_training_max': float(g.pos_frac_train.max())})
    pd.DataFrame(ft).to_csv(os.path.join(a.out, 'fits.csv'), index=False)

    # ---- outcome, in the words of RUNBOOK section 6
    c_ = {m: con[con.model == m].iloc[0] for m in MODELS}
    if not complete or n_deg or len(full_draws) < n_draws:
        outcome = 'not available (units missing or degenerate labels)'
    elif any(c_[m].reading == 'behind' for m in MODELS):
        outcome = 'LEAD REVERSED ON FRESH PATIENTS'
    elif not all(c_[m].reading == 'ahead' for m in MODELS):
        outcome = 'LEAD NOT SHOWN ON FRESH PATIENTS'
    elif any(c_[m].position_in_the_stored_range == 'below' for m in MODELS):
        outcome = 'LEAD PRESENT ON FRESH PATIENTS BUT SMALLER'
    else:
        outcome = 'LEAD PRESENT ON FRESH PATIENTS AT A SIZE INSIDE THE STORED RANGE'
    decision = {
        'post_hoc': True, 'complete': complete, 'units': int(len(df)), 'units_expected': expected, 'draws': n_draws, 'draws_with_all_units': len(full_draws),
        'degenerate_units': n_deg, 'candidates': [n for n, _ in CAND],
        'test': f'exact two-sided paired sign-flip test over the {n_draws} draws, per encoder; adjusted p = 2 x p (two encoders); ahead = mean D above 0 and adjusted p below 0.05',
        'smallest_attainable_adjusted_p': float(N_ENC * 2.0 / 2 ** n_draws), 'smallest_attainable_p_times_12_as_in_the_stored_tables': float(min(1.0, 12 * 2.0 / 2 ** n_draws)),
        'outcome': outcome,
        'per_encoder': {m: {k: (v.item() if hasattr(v, 'item') else v) for k, v in c_[m].items() if k not in ('model', 'quantum_arm', 'comparator')} for m in MODELS},
        'lead_by_qubit_count': {m: {int(r.q): float(r.lead_mean) for _, r in bq[bq.model == m].iterrows()} for m in MODELS},
        'stored_lead_by_qubit_count': stored_q,
        'best_classical_pick_counts': ok.best_pick.value_counts().to_dict(),
        'pool_counts': {k: counts[k] for k in ['training_pool_rows_outside_all_stored_subsets', 'test_rows_outside_all_stored_subsets',
                                                'disjoint_training_draws_that_fit', 'disjoint_test_draws_that_fit', 'draws_used']},
        'code_versions': int(df.code_md5.nunique()),
    }
    with open(os.path.join(a.out, 'decision.json'), 'w') as f:
        json.dump(decision, f, indent=1)
    print(json.dumps(decision, indent=1))
    print('wrote per_unit.csv per_draw.csv contrasts.csv by_q.csv reference_range.csv picks.csv fits.csv decision.json')


if __name__ == '__main__':
    main()
