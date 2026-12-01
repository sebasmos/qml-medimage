#!/usr/bin/env python
"""
flq_stage4_recount.py -- results/2026-11_favourable_regime_large_q, sensitivity check of RUNBOOK amendment 8:
independent recount of the screen.  Written from scratch before any part file of the check was read: it imports no
code of this folder or of the stored folders.  It starts from the part files (one JSON per unit and arm of the main
run, one JSON per unit of the check) and from the stored per-unit file of the combined table (16 qubits), selects
the best classical model among 19 and among 20 candidates again, recomputes the leads, their ratio, the two clauses
of the escalation rule and the change of the perceptron, and compares every number with the tables that
flq_stage4_agg.py wrote.

  python flq_stage4_recount.py [--prod .../work/qtn_large_q/prod] [--stage4 .../work/qtn_large_q/stage4] [--dir .]

Writes stage4_recount.csv (item, value of the tables, recounted value, agree 0/1).  No git.
"""
import argparse
import csv
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'work', 'qtn_large_q')
STORED = os.path.join(os.path.dirname(HERE), '2026-11_favourable_regime_svm_converged', 'combined_per_seed.csv')
ENC = ['medsiglip-448-v2', 'rad-dino']
SUBSET = [0, 1, 10, 11]
SIZES = [16, 20, 24, 28, 32]
# candidate, part file (arm), key of the CV accuracy, key of the test accuracy; this order is the tie order
CANDS = [('pca:logreg', 'wg2x', 'k4_pca_logreg_cv_acc', 'k4_pca_logreg_acc'),
         ('pca:svm_rbf', 'svm', 'rbf_cap_cv_acc', 'rbf_cap_acc'),
         ('pca:rf', 'orig', 'pca_rf_cv_acc', 'pca_rf_acc'),
         ('pca:hgb', 'orig', 'pca_hgb_cv_acc', 'pca_hgb_acc'),
         ('pca:mlp', 'orig', 'pca_mlp_cv_acc', 'pca_mlp_acc'),
         ('full:logreg', 'wg2x', 'k4_full_logreg_cv_acc', 'k4_full_logreg_acc'),
         ('full:svm_rbf', 'wg2x', 'k4_full_rbf_cv_acc', 'k4_full_rbf_acc'),
         ('full:rf', 'orig', 'full_rf_cv_acc', 'full_rf_acc'),
         ('full:hgb', 'orig', 'full_hgb_cv_acc', 'full_hgb_acc'),
         ('full:mlp', 'orig', 'full_mlp_cv_acc', 'full_mlp_acc'),
         ('pca:krr_rbf', 'cmp_pca', 'krr_rbf_cv_acc', 'krr_rbf_acc'),
         ('pca:mlp_retuned', 'cmp_pca', 'pca_mlp_rt_cv_acc', 'pca_mlp_rt_acc'),
         ('pca:hgb_retuned', 'cmp_pca', 'pca_hgb_rt_cv_acc', 'pca_hgb_rt_acc'),
         ('full:mlp_retuned', 'cmp_full', 'full_mlp_rt_cv_acc', 'full_mlp_rt_acc'),
         ('full:hgb_retuned', 'cmp_full', 'full_hgb_rt_cv_acc', 'full_hgb_rt_acc'),
         ('pca:mlp_widest_stage', 'mlp_pca', 'mlp_pca_cv_acc', 'mlp_pca_acc'),
         ('full:mlp_widest_stage', 'mlp_full', 'mlp_full_cv_acc', 'mlp_full_acc'),
         ('pca:svm_rbf_no_cap', 'svm', 'rbf_A_cv_acc', 'rbf_A_acc'),
         ('pca:svm_linear_no_cap', 'svm', 'lin_A_cv_acc', 'lin_A_acc')]
N_BEFORE_STAGE4 = 17                                # the stage 4 perceptron comes after the two stage 3 perceptron candidates
LATER = ('pca:svm_rbf_no_cap', 'pca:svm_linear_no_cap')


def first_max(cands):
    """cands: list of (name, cv, acc) in the order of the selection; the first one with the largest cv."""
    best = None
    for c in cands:
        if best is None or c[1] > best[1]:
            best = c
    return best


def mean(v):
    return sum(v) / float(len(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prod', default=os.path.join(WORK, 'prod'))
    ap.add_argument('--stage4', default=os.path.join(WORK, 'stage4'))
    ap.add_argument('--dir', default=HERE)
    a = ap.parse_args()

    def js(path):
        with open(path) as f:
            return json.load(f)
    stored = {}
    with open(STORED) as f:
        for r in csv.DictReader(f):
            if int(r['q']) == 16:
                stored[(r['model'], int(r['seed']))] = (float(r['q_A_acc']), r['best_all_pick'], float(r['best_all_cv_acc']), float(r['best_all_acc']))
    units = {}
    for enc in ENC:
        for q in SIZES:
            for s in SUBSET:
                name = f'{enc}_bsp_r2_q{q}_s{s}'
                p4 = os.path.join(a.stage4, 'parts', 'arms', name + '__mlp4.json')
                if not os.path.exists(p4):
                    continue
                d4 = js(p4)
                s4 = ('pca:mlp_stage4', float(d4['s4_cv_acc']), float(d4['s4_acc']))
                if q == 16:
                    q_acc, bp, bcv, bacc = stored[(enc, s)]
                    b19 = (bp, bcv, bacc)
                    b20 = s4 if (s4[1] > bcv or (s4[1] == bcv and bp in LATER)) else b19
                else:
                    cache, cands = {}, []
                    for nm, arm, kcv, kacc in CANDS:
                        if arm not in cache:
                            cache[arm] = js(os.path.join(a.prod, 'parts', 'arms', f'{name}__{arm}.json'))
                        cands.append((nm, float(cache[arm][kcv]), float(cache[arm][kacc])))
                    q_acc = float(cache['svm']['q_A_acc'])
                    b19 = first_max(cands)
                    b20 = first_max(cands[:N_BEFORE_STAGE4] + [s4] + cands[N_BEFORE_STAGE4:])
                units[(enc, q, s)] = {'lead19': q_acc - b19[2], 'lead20': q_acc - b20[2], 'pick20': b20[0], 'cv_gain': float(d4['s4_cv_acc']) - float(d4['s3_cv_acc_stored']),
                                      'acc_change': float(d4['s4_acc']) - float(d4['s3_acc_stored']), 'pat800': int(int(d4['s4_pat']) == 800),
                                      'largest': int(str(d4['s4_net']) in ('1280-640', '640-320-160')), 'changed': int(d4['s4_key'] != d4['s3_key_from_the_table'])}

    rows = []

    def add(item, table_value, mine, tol=1e-12):
        if isinstance(mine, str):
            ok = (str(table_value) == mine)
        elif mine is None or table_value is None or table_value == '':
            ok = (mine is None and table_value in (None, ''))
        else:
            ok = abs(float(table_value) - float(mine)) <= tol
        rows.append({'item': item, 'tables': table_value, 'recount': mine, 'agree': int(ok)})

    with open(os.path.join(a.dir, 'stage4_per_unit.csv')) as f:
        pu = {(r['model'], int(r['q']), int(r['seed'])): r for r in csv.DictReader(f)}
    add('units of the check in the tables', len(pu), len(units), tol=0)
    for k in sorted(units):
        tag = f'{k[0]}, q={k[1]}, seed {k[2]}'
        if k not in pu:
            add(f'unit in the table, {tag}', 0, 1, tol=0)
            continue
        add(f'lead with 19 candidates, {tag}', pu[k]['lead19'], units[k]['lead19'])
        add(f'lead with 20 candidates, {tag}', pu[k]['lead20'], units[k]['lead20'])
        add(f'best of 20 candidates, {tag}', pu[k]['best20_pick'], units[k]['pick20'])
    with open(os.path.join(a.dir, 'stage4_screen.csv')) as f:
        scr = {(r['scope'], int(r['q'])): r for r in csv.DictReader(f)}
    cell, esc = {}, set()
    for enc in ENC:
        for q in SIZES:
            g = [units[(enc, q, s)] for s in SUBSET if (enc, q, s) in units]
            if len(g) == len(SUBSET):
                cell[(enc, q)] = {'L19': mean([u['lead19'] for u in g]), 'L20': mean([u['lead20'] for u in g]), 'cv': mean([u['cv_gain'] for u in g]),
                                  'acc': mean([u['acc_change'] for u in g]), 'pat800': mean([u['pat800'] for u in g]), 'largest': mean([u['largest'] for u in g]),
                                  'changed': sum(u['changed'] for u in g)}
    done = [q for q in SIZES if all((enc, q) in cell for enc in ENC)]
    for (enc, q), c in sorted(cell.items()):
        t, tag = scr[(enc, q)], f'{enc}, q={q}'
        add(f'mean lead with 19 candidates, {tag}', t['lead19'], c['L19'])
        add(f'mean lead with 20 candidates, {tag}', t['lead20'], c['L20'])
        c1 = int((not c['L19'] > 0) or (c['L20'] / c['L19'] < 0.75))
        if c['L19'] > 0:
            add(f'ratio of the two leads, {tag}', t['ratio_lead20_to_lead19'], c['L20'] / c['L19'])
        add(f'clause 1, {tag}', t['clause1_ratio_below_0.75'], c1, tol=0)
        if c1 and q in done:
            esc.add(q)
        add(f'perceptron CV gain from stage 3 to 4, {tag}', t['perceptron_cv_gain_stage_3_to_4'], c['cv'])
        add(f'perceptron test accuracy change from stage 3 to 4, {tag}', t['perceptron_test_acc_change_stage_3_to_4'], c['acc'])
        add(f'share of picks at patience 800, {tag}', t['share_pick_at_patience_800'], c['pat800'])
        add(f'share of picks in the largest networks, {tag}', t['share_pick_in_the_largest_networks'], c['largest'])
        add(f'units with another pick, {tag}', t['units_with_another_pick'], c['changed'], tol=0)
        if q > 16 and 16 in done and q in done:
            c2 = int(not (c['L20'] > cell[(enc, 16)]['L20']))
            add(f'lead with 20 candidates minus the same at 16 qubits, {tag}', t['lead20_minus_lead20_at_16'], c['L20'] - cell[(enc, 16)]['L20'])
            add(f'clause 2, {tag}', t['clause2_lead20_not_above_lead20_at_16'], c2, tol=0)
            if c2:
                esc.update({q, 16})
    dec = js(os.path.join(a.dir, 'stage4_decision.json'))
    add('sizes with all eight units', ' '.join(str(q) for q in dec['sizes_with_all_eight_units']), ' '.join(str(q) for q in done))
    add('sizes to escalate', ' '.join(str(q) for q in dec['escalate']), ' '.join(str(q) for q in sorted(esc)))
    with open(os.path.join(a.dir, 'stage4_recount.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['item', 'tables', 'recount', 'agree'])
        w.writeheader()
        w.writerows(rows)
    print(f"recount of the stage 4 screen: {sum(r['agree'] for r in rows)} of {len(rows)} items agree")
    for r in rows:
        if not r['agree']:
            print('  DIFFERS:', r)


if __name__ == '__main__':
    main()
