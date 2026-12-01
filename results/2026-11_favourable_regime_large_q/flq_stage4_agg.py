#!/usr/bin/env python
"""
flq_stage4_agg.py -- results/2026-11_favourable_regime_large_q, sensitivity check of RUNBOOK amendment 8 (stage 4 of
the perceptron ladder on seeds 0, 1, 10, 11): the tables of the screen.  Written before any part file of the check
was read.

  python flq_stage4_agg.py [--root .../work/qtn_large_q/stage4] [--out .]

Reads the part files of the check (one JSON per unit), per_seed.csv of this folder (the 19 candidates of the units
at 20 qubits and above) and the stored combined table (16 qubits).  Writes
  stage4_per_unit.csv   one row per unit of the subset: the stage 4 perceptron, the best classical model with 19 and
                        with 20 candidates, the two leads, where the pick sits, cost and noise
  stage4_screen.csv     per encoder (and both together) and qubit count: mean leads on the four seeds, their ratio,
                        the two clauses of the escalation rule, the change of the perceptron, shares at the ends
  stage4_decision.json  which sizes are complete, which clause fires where, what an escalation would cost
Tables only; no git.
"""
import os
import sys

os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.dont_write_bytecode = True

import argparse  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
SVCD = os.path.join(RES, '2026-11_favourable_regime_svm_converged')
SCR = os.path.join(os.path.dirname(RES), 'work', 'qtn_large_q')
MODELS = ['medsiglip-448-v2', 'rad-dino']
SEEDS = [0, 1, 10, 11]
Q_ALL = [16, 20, 24, 28, 32]
RATIO_MIN = 0.75
UNITS_PER_SIZE = 40
# the 19 candidates in the order of the selection (first maximum of the CV accuracy), as per_seed.csv names them
ORDER19 = ['pca:logreg', 'pca:svm_rbf', 'pca:rf', 'pca:hgb', 'pca:mlp', 'full:logreg', 'full:svm_rbf', 'full:rf', 'full:hgb', 'full:mlp',
           'pca:krr_rbf', 'pca:mlp_retuned', 'pca:hgb_retuned', 'full:mlp_retuned', 'full:hgb_retuned', 'pca:mlp_widest_stage', 'full:mlp_widest_stage',
           'pca:svm_rbf_no_cap', 'pca:svm_linear_no_cap']
S4 = 'pca:mlp_stage4'
AFTER_S4 = ['pca:svm_rbf_no_cap', 'pca:svm_linear_no_cap']        # the candidates that come after the stage 4 perceptron in the order
LARGEST_NETS = ['1280-640', '640-320-160']


def slug(name):
    return 'c_' + name.replace(':', '_')


def unit_name(model, q, seed):
    return f'{model}_bsp_r2_q{q}_s{seed}'


def pick20_by_rule(best_pick, best_cv, s4_cv):
    """The stage 4 perceptron is placed after the two stage 3 perceptron candidates: it is the best of the 20 if its
    CV accuracy is above the best of the 19, or equal to it while that best comes after it in the order."""
    return (s4_cv > best_cv) or (s4_cv == best_cv and best_pick in AFTER_S4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=os.path.join(SCR, 'stage4'))
    ap.add_argument('--out', default=HERE)
    ap.add_argument('--tables', default=HERE, help='folder of per_seed.csv')
    a = ap.parse_args()
    per = pd.read_csv(os.path.join(a.tables, 'per_seed.csv'), float_precision='round_trip')
    st = pd.read_csv(os.path.join(SVCD, 'combined_per_seed.csv'), float_precision='round_trip')
    st = st[st.q == 16]
    rows = []
    for m in MODELS:
        for q in Q_ALL:
            for s in SEEDS:
                p = os.path.join(a.root, 'parts', 'arms', unit_name(m, q, s) + '__mlp4.json')
                if not os.path.exists(p):
                    continue
                with open(p) as f:
                    d = json.load(f)
                assert d['model'] == m and int(d['q']) == q and int(d['seed']) == s and int(d['s3_pick_same_as_stored']) == 1, p
                s3_cv, s3_acc, s4_cv, s4_acc = float(d['s3_cv_acc_stored']), float(d['s3_acc_stored']), float(d['s4_cv_acc']), float(d['s4_acc'])
                if q == 16:
                    u = st[(st.model == m) & (st.seed == s)]
                    assert len(u) == 1
                    u = u.iloc[0]
                    q_acc, b_pick, b_cv, b_acc = float(u.q_A_acc), str(u.best_all_pick), float(u.best_all_cv_acc), float(u.best_all_acc)
                    full_order_same = np.nan
                    src = 'stored combined table'
                else:
                    u = per[(per.model == m) & (per.q == q) & (per.seed == s)]
                    assert len(u) == 1, f'unit {m} {q} {s} is not in per_seed.csv'
                    u = u.iloc[0]
                    q_acc, b_pick, b_cv, b_acc = float(u.q_A_acc), str(u.best_all_pick), float(u.best_all_cv_acc), float(u.best_all_acc)
                    assert abs(float(u[slug('pca:mlp_widest_stage') + '_cv_acc']) - s3_cv) < 1e-12 and abs(float(u[slug('pca:mlp_widest_stage') + '_acc']) - s3_acc) < 1e-12, \
                        'the stage 3 perceptron of the part file is not the one of per_seed.csv'
                    # the selection among 20 again in full: the order of the 19 with the stage 4 perceptron after the two stage 3 perceptrons
                    names = ORDER19[:17] + [S4] + ORDER19[17:]
                    cvs = [s4_cv if n == S4 else float(u[slug(n) + '_cv_acc']) for n in names]
                    full_order_same = int((names[int(np.argmax(cvs))] == S4) == pick20_by_rule(b_pick, b_cv, s4_cv))
                    src = 'per_seed.csv of this run'
                use4 = bool(pick20_by_rule(b_pick, b_cv, s4_cv))
                b20_pick, b20_cv, b20_acc = (S4, s4_cv, s4_acc) if use4 else (b_pick, b_cv, b_acc)
                net = str(d['s4_net'])
                rows.append({'model': m, 'q': q, 'seed': s, 'features': d['features'], 'source_of_the_19_candidates': src, 'q_acc': q_acc,
                             'best19_pick': b_pick, 'best19_cv_acc': b_cv, 'best19_acc': b_acc, 'lead19': q_acc - b_acc,
                             'best20_pick': b20_pick, 'best20_cv_acc': b20_cv, 'best20_acc': b20_acc, 'lead20': q_acc - b20_acc,
                             'stage4_perceptron_is_the_best_of_20': int(use4), 'rule_and_full_order_agree': full_order_same,
                             's3_cv_acc': s3_cv, 's3_acc': s3_acc, 's4_cv_acc': s4_cv, 's4_acc': s4_acc, 's4_cv_gain': s4_cv - s3_cv, 's4_acc_change': s4_acc - s3_acc,
                             's4_pick_changed': int(d['s4_pick_changed']), 's4_refit': int(d['s4_refit']), 's4_pick_stage': int(d['s4_pick_stage']),
                             's4_alpha': float(d['s4_alpha']), 's4_net': net, 's4_lr': float(d['s4_lr']), 's4_pat': int(d['s4_pat']),
                             'pick_at_patience_800': int(int(d['s4_pat']) == 800), 'pick_in_the_largest_networks': int(net in LARGEST_NETS),
                             'pick_at_the_highest_learning_rate': int(np.isclose(float(d['s4_lr']), 0.1)), 'pick_at_the_highest_alpha': int(np.isclose(float(d['s4_alpha']), 10.0)),
                             'pick_at_patience_10': int(int(d['s4_pat']) == 10), 'pick_at_the_lowest_learning_rate': int(np.isclose(float(d['s4_lr']), 1e-4)),
                             'pick_at_alpha_zero': int(float(d['s4_alpha']) == 0.0), 'pick_in_the_smallest_network': int(net == '256-128'),
                             'n_points_stages_0_3': int(d['n_points_stages_0_3']), 'n_new_points': int(d['n_new_points']), 'n_fits_per_fold': int(d['n_fits_per_fold']),
                             's4_cv_fits_at_limit': int(d['s4_cv_fits_at_limit']), 's4_max_cv_epochs': int(d['s4_max_cv_epochs']), 's4_n_cv_fits_failed': int(d['s4_n_cv_fits_failed']),
                             's4_refit_epochs': int(d['s4_refit_epochs']), 's4_refit_at_limit': int(d['s4_refit_at_limit']),
                             'cpu_hours_of_the_fits': float(d['s4_fit_cpu_sec']) / 3600.0, 'n_starts': int(d['n_starts']), 'hosts_of_the_fits': d['hosts_of_the_fits'],
                             'cpu_models_of_the_fits': d['cpu_models_of_the_fits'], 'n_stored_points_fitted_again': int(d['n_stored_points_fitted_again']),
                             'n_stored_points_equal_in_all_folds': int(d['n_stored_points_equal_in_all_folds']),
                             'max_abs_diff_fold_acc_of_a_stored_point': float(d['max_abs_diff_fold_acc_of_a_stored_point']),
                             'max_abs_diff_cv_acc_of_a_stored_point': float(d['max_abs_diff_cv_acc_of_a_stored_point']),
                             'features_max_abs_diff_vs_copy_of_the_svm_run': d.get('features_max_abs_diff_vs_copy_of_the_svm_run', np.nan),
                             'labels_equal_to_copy_of_the_svm_run': d.get('labels_equal_to_copy_of_the_svm_run', np.nan)})
    if not rows:
        raise SystemExit('no unit of the check is finished')
    pu = pd.DataFrame(rows).sort_values(['model', 'q', 'seed']).reset_index(drop=True)
    pu.to_csv(os.path.join(a.out, 'stage4_per_unit.csv'), index=False)

    # the eight units at 16 qubits against the run on 4 to 16 qubits (the same units, features and stage), where its table is committed
    other = os.path.join(RES, '2026-11_favourable_regime_comparators_mlp_stage4_subset', 'per_unit.csv')
    mine = pu[pu.q == 16]
    if os.path.exists(other) and len(mine):
        o = pd.read_csv(other, dtype={'s4_pca_net': str}, float_precision='round_trip')
        o = o[o.q == 16]
        xr = []
        for _, r in mine.iterrows():
            h = o[(o.model == r.model) & (o.seed == r.seed)]
            if len(h) != 1:
                continue
            h = h.iloc[0]
            same = int(np.isclose(float(h.s4_pca_alpha), r.s4_alpha) and str(h.s4_pca_net) == str(r.s4_net) and np.isclose(float(h.s4_pca_lr), r.s4_lr) and int(h.s4_pca_pat) == int(r.s4_pat))
            xr.append({'model': r.model, 'seed': int(r.seed), 'same_stage4_pick': same,
                       'pick_this_run': f'{r.s4_alpha:g}|{r.s4_net}|{r.s4_lr:g}|{int(r.s4_pat)}', 'pick_other_run': f'{float(h.s4_pca_alpha):g}|{h.s4_pca_net}|{float(h.s4_pca_lr):g}|{int(h.s4_pca_pat)}',
                       's4_cv_acc_this_run': r.s4_cv_acc, 's4_cv_acc_other_run': float(h.s4_pca_cv_acc), 'absdiff_s4_cv_acc': abs(r.s4_cv_acc - float(h.s4_pca_cv_acc)),
                       's4_acc_this_run': r.s4_acc, 's4_acc_other_run': float(h.s4_pca_acc), 'absdiff_s4_acc': abs(r.s4_acc - float(h.s4_pca_acc)),
                       'lead19_this_run': r.lead19, 'lead19_other_run': float(h.lead19), 'lead20_this_run': r.lead20, 'lead20_other_run': float(h.lead20),
                       'absdiff_lead20': abs(r.lead20 - float(h.lead20)), 'n_new_points_this_run': int(r.n_new_points), 'n_new_points_other_run': int(h.s4_pca_n_new_points),
                       'cpu_models_this_run': r.cpu_models_of_the_fits, 'host_other_run': h.s4_host})
        if xr:
            pd.DataFrame(xr).sort_values(['model', 'seed']).to_csv(os.path.join(a.out, 'stage4_vs_run10.csv'), index=False)

    # the lead on all 20 seeds with the 19 candidates, beside the subset
    all20 = {}
    for m in MODELS:
        g = st[st.model == m]
        all20[(m, 16)] = float((g.q_A_acc - g.best_all_acc).mean()) if len(g) == 20 else np.nan
        for q in Q_ALL[1:]:
            g = per[(per.model == m) & (per.q == q)]
            all20[(m, q)] = float(g.lead_best.astype(float).mean()) if len(g) == 20 else np.nan
    complete = [q for q in Q_ALL if len(pu[pu.q == q]) == len(MODELS) * len(SEEDS)]

    def cellmean(m, q, col):
        g = pu[(pu.model == m) & (pu.q == q)]
        return float(g[col].mean()) if len(g) == len(SEEDS) else np.nan
    scr = []
    for scope, ms in [(m, [m]) for m in MODELS] + [('both encoders', MODELS)]:
        for q in Q_ALL:
            g = pu[pu.model.isin(ms) & (pu.q == q)]
            if len(g) == 0:
                continue
            full = len(g) == len(ms) * len(SEEDS)
            L19, L20 = float(g.lead19.mean()), float(g.lead20.mean())
            r = {'scope': scope, 'q': q, 'n_units': int(len(g)), 'all_units_of_the_subset_finished': int(full), 'lead19': L19, 'lead20': L20,
                 'ratio_lead20_to_lead19': L20 / L19 if L19 > 0 else np.nan,
                 'lead19_on_all_20_seeds': all20[(scope, q)] if scope in MODELS else float(np.mean([all20[(m, q)] for m in MODELS])),
                 'units_ahead_with_19': int((g.lead19 > 1e-12).sum()), 'units_ahead_with_20': int((g.lead20 > 1e-12).sum()),
                 'units_where_the_stage4_perceptron_is_the_best_of_20': int(g.stage4_perceptron_is_the_best_of_20.sum()),
                 'perceptron_cv_gain_stage_3_to_4': float(g.s4_cv_gain.mean()), 'perceptron_test_acc_change_stage_3_to_4': float(g.s4_acc_change.mean()),
                 'units_with_another_pick': int(g.s4_pick_changed.sum()), 'units_test_acc_higher': int((g.s4_acc_change > 1e-12).sum()),
                 'units_test_acc_equal': int((g.s4_acc_change.abs() <= 1e-12).sum()), 'units_test_acc_lower': int((g.s4_acc_change < -1e-12).sum()),
                 'share_pick_at_patience_800': float(g.pick_at_patience_800.mean()), 'share_pick_in_the_largest_networks': float(g.pick_in_the_largest_networks.mean()),
                 'share_pick_at_the_highest_learning_rate': float(g.pick_at_the_highest_learning_rate.mean()), 'share_pick_at_the_highest_alpha': float(g.pick_at_the_highest_alpha.mean()),
                 'share_pick_at_patience_10': float(g.pick_at_patience_10.mean()), 'share_pick_at_the_lowest_learning_rate': float(g.pick_at_the_lowest_learning_rate.mean()),
                 'share_pick_at_alpha_zero': float(g.pick_at_alpha_zero.mean()), 'share_pick_in_the_smallest_network': float(g.pick_in_the_smallest_network.mean()),
                 'cpu_hours_per_unit': float(g.cpu_hours_of_the_fits.mean()), 'cv_fits_at_the_epoch_limit': int(g.s4_cv_fits_at_limit.sum()),
                 'largest_difference_of_a_stored_point_fitted_again': float(g.max_abs_diff_fold_acc_of_a_stored_point.max()),
                 'cpu_models_of_the_fits': '; '.join(sorted({x for v in g.cpu_models_of_the_fits for x in str(v).split(';')}))}
            # the two clauses are read per encoder, on a size whose four seeds are all finished
            r['clause1_ratio_below_0.75'] = np.nan
            r['lead20_minus_lead20_at_16'] = np.nan
            r['lead19_minus_lead19_at_16'] = np.nan
            r['clause2_lead20_not_above_lead20_at_16'] = np.nan
            if scope in MODELS and full:
                r['clause1_ratio_below_0.75'] = int((not L19 > 0) or (L20 / L19 < RATIO_MIN))
                if q > 16 and 16 in complete:
                    r['lead20_minus_lead20_at_16'] = L20 - cellmean(scope, 16, 'lead20')
                    r['lead19_minus_lead19_at_16'] = L19 - cellmean(scope, 16, 'lead19')
                    r['clause2_lead20_not_above_lead20_at_16'] = int(not (L20 > cellmean(scope, 16, 'lead20')))
            scr.append(r)
    scr = pd.DataFrame(scr)
    scr.to_csv(os.path.join(a.out, 'stage4_screen.csv'), index=False)

    enc = scr[scr.scope.isin(MODELS)]
    dec = {'sizes_with_all_eight_units': complete, 'clause1': {}, 'clause2': {}, 'escalate': [], 'screen_complete_16_20_24': bool(all(q in complete for q in (16, 20, 24)))}
    esc = set()
    for q in complete:
        c1 = enc[(enc.q == q)]['clause1_ratio_below_0.75']
        dec['clause1'][str(q)] = {r.scope: (None if pd.isna(r['clause1_ratio_below_0.75']) else int(r['clause1_ratio_below_0.75'])) for _, r in enc[enc.q == q].iterrows()}
        if (c1 == 1).any():
            esc.add(q)
        if q > 16 and 16 in complete:
            dec['clause2'][str(q)] = {r.scope: (None if pd.isna(r['clause2_lead20_not_above_lead20_at_16']) else int(r['clause2_lead20_not_above_lead20_at_16']))
                                      for _, r in enc[enc.q == q].iterrows()}
            if (enc[enc.q == q]['clause2_lead20_not_above_lead20_at_16'] == 1).any():
                esc.update({q, 16})
    dec['escalate'] = sorted(esc)
    h = float(pu.cpu_hours_of_the_fits.mean())
    dec['cpu_hours_per_unit_measured'] = h
    dec['cpu_hours_of_the_units_finished'] = float(pu.cpu_hours_of_the_fits.sum())
    dec['further_units_per_escalated_size'] = UNITS_PER_SIZE - len(MODELS) * len(SEEDS)
    dec['cpu_hours_of_the_escalation_estimate'] = float(len(esc) * (UNITS_PER_SIZE - len(MODELS) * len(SEEDS)) * h)
    dec['note'] = ('Screen on four seeds per encoder: descriptive, no paired test can be read (smallest two-sided p 0.125). The headline outcome of this folder is the one '
                   'by the rule fixed in advance (decision.json); an escalation is started only after the coordinator has answered.')
    with open(os.path.join(a.out, 'stage4_decision.json'), 'w') as f:
        json.dump(dec, f, indent=1)
    print(f"units of the check finished: {len(pu)}; sizes with all eight units: {complete}; rule and full order agree in "
          f"{int(pu.rule_and_full_order_agree.fillna(1).sum())} of {len(pu)} units")
    print('wrote stage4_per_unit.csv stage4_screen.csv stage4_decision.json')


if __name__ == '__main__':
    main()
