#!/usr/bin/env python
"""
svc_combined.py -- results/2026-11_favourable_regime_svm_converged: the combined table of RUNBOOK section 7, the
lead of the quantum SVM fitted with no iteration cap over the best classical model of the fully enlarged set.

  python svc_combined.py [--mlp_folder DIR] [--stage K] [--out .]

Fully enlarged set, in this order (first maximum of the CV accuracy): the ten stored candidates of the second
widening at stage 5, the five candidates of the comparators run, the perceptron at its widest stage on the reduced
features and on the full embedding, the RBF SVM and the linear SVM fitted with no cap (selection A of this folder).

Reads aggregates only: per_seed.csv of this folder (svc_aggregate.py), per_seed.csv of the comparators run and of
the folder that holds the widest stage of the perceptron ladder, and the stored contrasts of the earlier folders
for the history table.  Writes combined_per_seed.csv, combined_contrasts.csv, combined_by_q.csv,
combined_picks.csv, combined_history.csv and combined.json.  No git.
"""
import argparse
import importlib.util
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
CMP = os.path.join(RES, '2026-11_favourable_regime_comparators')
MLP = os.path.join(RES, '2026-11_favourable_regime_comparators_mlp')
WG = os.path.join(RES, '2026-11_favourable_regime_widegrid')
WG2 = os.path.join(RES, '2026-11_favourable_regime_widegrid2')


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


wga = _load('wg_aggregate', os.path.join(WG, 'wg_aggregate.py'))
agg = _load('svc_aggregate', os.path.join(HERE, 'svc_aggregate.py'))     # pools, paired test with the tie tolerance
MODELS, QS, SEEDSETS, KEYS, FAMILY, ALPHA, RATIO_MIN = agg.MODELS, agg.QS, agg.SEEDSETS, agg.KEYS, agg.FAMILY, agg.ALPHA, agg.RATIO_MIN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mlp_folder', default=MLP, help='the folder whose per_seed.csv holds the widest stage of the perceptron ladder')
    ap.add_argument('--stage', type=int, default=3, help='the widest stage of the perceptron ladder')
    ap.add_argument('--out', default=HERE)
    a = ap.parse_args()
    K = a.stage
    mine = pd.read_csv(os.path.join(a.out, 'per_seed.csv'), float_precision='round_trip')
    st = pd.read_csv(os.path.join(CMP, 'per_seed.csv'), float_precision='round_trip')
    mp = pd.read_csv(os.path.join(a.mlp_folder, 'per_seed.csv'), float_precision='round_trip')
    cd = json.load(open(os.path.join(CMP, 'decision.json')))
    assert len(mine) == 200 and len(st) == 200 and len(mp) == 200
    wide = [f's{K}_pca_cv_acc', f's{K}_pca_acc', f's{K}_full_cv_acc', f's{K}_full_acc']
    df = mine[KEYS + ['q_A_acc', 'q_A_cv_acc', 'rbf_A_cv_acc', 'rbf_A_acc', 'lin_A_cv_acc', 'lin_A_acc', 'best_A_acc', 'q_stored_acc']] \
        .merge(st[KEYS + [p + s for _, p in agg.STORED_POOL + agg.NEW_POOL for s in ('_cv_acc', '_acc')] + ['best_enlarged_acc', f'k5_bestpooled_acc']],
               on=KEYS, validate='one_to_one') \
        .merge(mp[KEYS + wide + [f's{K}_best_acc']], on=KEYS, validate='one_to_one')
    assert len(df) == 200
    df = df.sort_values(KEYS).reset_index(drop=True)
    pool = agg.STORED_POOL + agg.NEW_POOL + [('pca:mlp_widest_stage', f's{K}_pca'), ('full:mlp_widest_stage', f's{K}_full')] + agg.conv_pool('A')
    agg.pick_first_max(df, pool, 'best_all')
    df[KEYS + ['q_A_acc', 'best_all_pick', 'best_all_cv_acc', 'best_all_acc']].to_csv(os.path.join(a.out, 'combined_per_seed.csv'), index=False)

    # ---- the lead per encoder and seed set
    rows = []
    for ss, seeds in SEEDSETS.items():
        sub = df[df.seed.isin(list(seeds))]
        for m, g in sub.groupby('model'):
            r = agg.paired(agg.seed_mean(g, 'q_A_acc'), agg.seed_mean(g, 'best_all_acc'))
            rows.append({'seedset': ss, 'model': m, 'quantum_arm': 'quantum SVM, no cap', 'comparator': 'best classical model of the fully enlarged set', **r,
                         'p_adjusted': float(min(1.0, FAMILY * r['p_two_sided'])),
                         'adjustment': f'{FAMILY} x p, upper bound of the Holm p in the family of {FAMILY} maps'})
    con = pd.DataFrame(rows)
    con['favourable'] = ((con.delta_mean > 0) & (con.p_adjusted < ALPHA)).astype(int)
    con['unfavourable'] = ((con.delta_mean < 0) & (con.p_adjusted < ALPHA)).astype(int)
    con['reading'] = np.where(con.favourable == 1, 'ahead', np.where(con.unfavourable == 1, 'behind', 'tie'))
    con.to_csv(os.path.join(a.out, 'combined_contrasts.csv'), index=False)

    # ---- by qubit count (20 seeds, descriptive, unadjusted p)
    bq = []
    for (m, q), g in df.groupby(['model', 'q']):
        gs = g.sort_values('seed')
        x = agg.paired(gs.q_A_acc.to_numpy(), gs.best_all_acc.to_numpy())
        bq.append({'model': m, 'q': q, 'n_seeds': int(len(g)), 'quantum_svm_no_cap_test_acc': float(g.q_A_acc.mean()),
                   'best_classical_model_test_acc': float(g.best_all_acc.mean()), 'lead_over_the_best_classical_model': x['delta_mean'],
                   'seeds_ahead': x['wins'], 'seeds_tied': x['ties'], 'seeds_behind': x['losses'], 'p_unadjusted': x['p_two_sided']})
    bq = pd.DataFrame(bq)
    bq.to_csv(os.path.join(a.out, 'combined_by_q.csv'), index=False)

    # ---- which candidate is the best classical model
    pk = []
    for scope, g in [('both encoders', df)] + [(m, df[df.model == m]) for m in MODELS]:
        for name, _ in pool:
            pk.append({'scope': scope, 'candidate': name, 'n_units': int(len(g)), 'picked': int((g.best_all_pick == name).sum())})
    pd.DataFrame(pk).to_csv(os.path.join(a.out, 'combined_picks.csv'), index=False)

    # ---- history of the lead (stored numbers beside the new one), same statistic at every step
    w2 = pd.read_csv(os.path.join(WG2, 'map_level.csv'))
    w2 = w2[(w2.stage == 5) & (w2.metric == 'acc') & (w2.variant == 'bsp_r2') & (w2.comparator == 'bestpooled')]
    hist = []
    steps = [('second widening, stage 5: stored best classical model (ten candidates)', 'q_stored_acc', 'k5_bestpooled_acc', 'stored'),
             ('comparators run: enlarged set (kernel ridge, retuned perceptron and boosting added)', 'q_stored_acc', 'best_enlarged_acc', 'stored'),
             (f'perceptron ladder, stage {K}: enlarged set with the widened perceptron', 'q_stored_acc', f's{K}_best_acc', 'stored'),
             ('this folder: enlarged set of the comparators run with the SVMs fitted with no cap', 'q_A_acc', 'best_A_acc', 'new'),
             ('combined: fully enlarged set (all of the above), quantum SVM with no cap', 'q_A_acc', 'best_all_acc', 'new'),
             ('reference (amendment 1): the same fully enlarged set against the stored quantum SVM, whose fits never reached the cap either',
              'q_stored_acc', 'best_all_acc', 'new')]
    for ss, seeds in SEEDSETS.items():
        sub = df[df.seed.isin(list(seeds))]
        for m, g in sub.groupby('model'):
            o = w2[(w2.seedset == ss) & (w2.model == m)].iloc[0]
            hist.append({'step': 'original run: its best classical model (stored)', 'kind': 'stored', 'seedset': ss, 'model': m, 'lead': float(o.orig_delta_mean),
                         'p_adjusted': np.nan, 'seeds_ahead': np.nan, 'n_seeds': int(o.n_seeds)})
            for name, qc, cc, kind in steps:
                r = agg.paired(agg.seed_mean(g, qc), agg.seed_mean(g, cc))
                hist.append({'step': name, 'kind': kind, 'seedset': ss, 'model': m, 'lead': r['delta_mean'],
                             'p_adjusted': float(min(1.0, FAMILY * r['p_two_sided'])), 'seeds_ahead': r['wins'], 'n_seeds': r['n_seeds']})
    hist = pd.DataFrame(hist)
    hist.to_csv(os.path.join(a.out, 'combined_history.csv'), index=False)

    orig = {m: float(cd['verdict']['q_svm']['lead_ratios'][m]['lead_original_run']) for m in MODELS}

    def c_(ss, m):
        return con[(con.seedset == ss) & (con.model == m)].iloc[0]
    cells = {f'{m} {ss}': {'reading': c_(ss, m).reading, 'lead': float(c_(ss, m).delta_mean), 'p_adjusted': float(c_(ss, m).p_adjusted),
                           'seeds_ahead': int(c_(ss, m).wins), 'seeds_tied': int(c_(ss, m).ties), 'seeds_behind': int(c_(ss, m).losses)}
             for m in MODELS for ss in SEEDSETS}
    ratios = {m: float(c_('s0-19', m).delta_mean) / orig[m] for m in MODELS}
    all_ahead = all(cells[f'{m} {ss}']['reading'] == 'ahead' for m in MODELS for ss in ['s0-9', 's10-19'])
    res = {'definition': 'RUNBOOK section 7', 'units': int(len(df)), 'perceptron_widest_stage': K, 'perceptron_folder': os.path.relpath(a.mlp_folder, RES),
           'perceptron_parts_folder': os.path.join(os.path.abspath(a.mlp_folder), 'parts', 'unit') if os.path.isdir(os.path.join(a.mlp_folder, 'parts', 'unit'))
           else os.path.join(MLP, 'parts', 'unit'),
           'candidates_in_order': [n for n, _ in pool], 'cells': cells, 'lead_20_seeds': {m: cells[f'{m} s0-19']['lead'] for m in MODELS},
           'lead_original_run': orig, 'ratio_to_the_original_lead': ratios, 'lead_ratio_floor': RATIO_MIN,
           'reference_lead_with_the_stored_quantum_svm': {m: {ss: float(hist[(hist.step.str.startswith('reference (amendment 1)')) & (hist.model == m) &
                                                                           (hist.seedset == ss)].lead.iloc[0]) for ss in SEEDSETS} for m in MODELS},
           'ahead_in_both_encoders_and_both_seed_sets': bool(all_ahead),
           'reading_in_the_words_of_the_rule': ('LEAD SURVIVES (gain kept)' if all_ahead and min(ratios.values()) >= RATIO_MIN else
                                                'LEAD NARROWS (gain reduced): ahead at less than half of the original lead' if all_ahead else
                                                'LEAD NARROWS (gain reduced): not ahead of the best classical model of the fully enlarged set in every encoder and seed set'),
           'lead_by_qubit_count': {m: {int(r.q): float(r.lead_over_the_best_classical_model) for _, r in bq[bq.model == m].iterrows()} for m in MODELS},
           'best_classical_pick_counts': df.best_all_pick.value_counts().to_dict()}
    with open(os.path.join(a.out, 'combined.json'), 'w') as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))
    print(hist[hist.seedset == 's0-19'].to_string(index=False))
    print('wrote combined_per_seed.csv combined_contrasts.csv combined_by_q.csv combined_picks.csv combined_history.csv combined.json')


if __name__ == '__main__':
    main()
