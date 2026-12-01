#!/usr/bin/env python
"""
flq_recount.py -- results/2026-11_favourable_regime_large_q: independent recount.  Written from scratch: it imports no
code of this folder or of the stored folders, reads the part files of the run (one JSON per unit and arm) and the
stored per-unit file of the combined table, selects the best classical model of every unit again, recomputes the
leads, the exact sign-flip p values, the readings and the outcome with its own code, and compares every number with
the tables that flq_aggregate.py wrote (series.csv, per_seed.csv, decision.json).

  python flq_recount.py [--root /orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/qtn_large_q/prod] [--dir .]

Writes recount.csv (one row per item: the value of the tables, the recounted value, agree 0/1).  No git.
"""
import argparse
import csv
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
STORED = os.path.join(os.path.dirname(HERE), '2026-11_favourable_regime_svm_converged', 'combined_per_seed.csv')
ENC = ['medsiglip-448-v2', 'rad-dino']
SETS = [('s0-9', list(range(0, 10))), ('s10-19', list(range(10, 20))), ('s0-19', list(range(0, 20)))]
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
BEST = 'best classical model (19 candidates)'
RBF = 'tuned RBF SVM, no cap'


def flip_p(d):
    """Exact two-sided sign-flip p of the mean of d: share of the 2^n sign patterns whose |mean| is at least the
    observed |mean| (tolerance 1e-12), by full enumeration."""
    d = np.asarray(d, dtype=np.float64)
    n = len(d)
    obs = abs(d.mean())
    count, total, step = 0, 2 ** n, 2 ** 16
    for start in range(0, total, step):
        codes = np.arange(start, min(start + step, total), dtype=np.int64)
        signs = 1.0 - 2.0 * ((codes[:, None] >> np.arange(n)[None, :]) & 1)
        count += int((np.abs(signs @ d) / n >= obs - 1e-12).sum())
    return count / total


def cell_stats(q_acc, c_acc):
    d = np.asarray(q_acc, float) - np.asarray(c_acc, float)
    p = flip_p(d)
    padj = min(1.0, 12.0 * p)
    m = float(d.mean())
    word = 'ahead' if (m > 0 and padj < 0.05) else 'behind' if (m < 0 and padj < 0.05) else 'tie'
    return {'lead': m, 'ahead': int((d > 1e-12).sum()), 'tied': int((np.abs(d) <= 1e-12).sum()), 'behind': int((d < -1e-12).sum()), 'p': p, 'p_adjusted': padj, 'reading': word}


def outcome(s0, s1, sa, r0, r1, ra):
    both = s0['reading'] == 'ahead' and s1['reading'] == 'ahead'
    if both and s0['lead'] > r0 and s1['lead'] > r1:
        return 'GROWS'
    if both and sa['lead'] >= 0.5 * ra:
        return 'PERSISTS'
    if s0['lead'] > 0 and s1['lead'] > 0:
        return 'SHRINKS'
    if s0['reading'] == 'behind' and s1['lead'] < 0:
        return 'REVERSED'
    return 'NO LEAD'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=os.path.join(os.path.dirname(os.path.dirname(HERE)), 'work', 'qtn_large_q', 'prod'))
    ap.add_argument('--dir', default=HERE)
    a = ap.parse_args()
    dec = json.load(open(os.path.join(a.dir, 'decision.json')))
    qs = [int(q) for q in dec['complete_qubit_counts']]
    arms_dir = os.path.join(a.root, 'parts', 'arms')

    def part(enc, q, seed, arm):
        with open(os.path.join(arms_dir, f'{enc}_bsp_r2_q{q}_s{seed}__{arm}.json')) as f:
            return json.load(f)

    # ---- every unit again from its part files
    units = {}
    for enc in ENC:
        for q in qs:
            for seed in range(20):
                bp = os.path.join(a.root, 'parts', 'build', f'{enc}_bsp_r2_q{q}_s{seed}.json')
                if json.load(open(bp)).get('degenerate'):
                    continue
                cache = {}
                best, best_cv = None, -np.inf
                for name, arm, kcv, kacc in CANDS:
                    if arm not in cache:
                        cache[arm] = part(enc, q, seed, arm)
                    cv = float(cache[arm][kcv])
                    if cv > best_cv:                         # strictly larger: the first maximum in the order of CANDS
                        best, best_cv = (name, float(cache[arm][kacc])), cv
                svm = cache['svm']
                units[(enc, q, seed)] = {'q_acc': float(svm['q_A_acc']), 'rbf_acc': float(svm['rbf_A_acc']), 'best_pick': best[0], 'best_acc': best[1], 'best_cv': best_cv}
    # ---- the stored series from the stored per-unit file
    stored = {}
    with open(STORED) as f:
        for r in csv.DictReader(f):
            stored[(r['model'], int(r['q']), int(r['seed']))] = (float(r['q_A_acc']), float(r['best_all_acc']))

    # ---- the tables of the aggregation
    series = {}
    with open(os.path.join(a.dir, 'series.csv')) as f:
        for r in csv.DictReader(f):
            series[(r['comparator'], r['model'], int(r['q']), r['seedset'])] = r
    per = {}
    with open(os.path.join(a.dir, 'per_seed.csv')) as f:
        for r in csv.DictReader(f):
            per[(r['model'], int(r['q']), int(r['seed']))] = r

    rows = []

    def add(item, table_value, mine, tol=1e-12):
        if isinstance(mine, str) or mine is None:
            ok = (str(table_value) == str(mine))
        else:
            ok = abs(float(table_value) - float(mine)) <= tol
        rows.append({'item': item, 'tables': table_value, 'recount': mine, 'agree': int(ok)})

    ref = {}
    for enc in ENC:
        for name, seeds in SETS:
            qa = [stored[(enc, 16, s)][0] for s in seeds]
            ba = [stored[(enc, 16, s)][1] for s in seeds]
            ref[(enc, name)] = float(np.mean(np.asarray(qa) - np.asarray(ba)))
        for q in [4, 6, 8, 11, 16]:
            for name, seeds in SETS:
                d = [stored[(enc, q, s)][0] - stored[(enc, q, s)][1] for s in seeds]
                add(f'stored lead, {enc}, q={q}, {name}', series[(BEST, enc, q, name)]['lead'], float(np.mean(d)))
    cats = {}
    for enc in ENC:
        for q in qs:
            st = {}
            for name, seeds in SETS:
                seeds_ok = [s for s in seeds if (enc, q, s) in units]
                c = cell_stats([units[(enc, q, s)]['q_acc'] for s in seeds_ok], [units[(enc, q, s)]['best_acc'] for s in seeds_ok])
                st[name] = c
                t = series[(BEST, enc, q, name)]
                tag = f'{enc}, q={q}, {name}'
                add(f'lead over the best classical model, {tag}', t['lead'], c['lead'])
                add(f'seeds ahead, {tag}', t['seeds_ahead'], c['ahead'], tol=0)
                add(f'seeds behind, {tag}', t['seeds_behind'], c['behind'], tol=0)
                add(f'p two-sided, {tag}', t['p_two_sided'], c['p'])
                add(f'reading, {tag}', t['reading'], c['reading'])
                r_ = cell_stats([units[(enc, q, s)]['q_acc'] for s in seeds_ok], [units[(enc, q, s)]['rbf_acc'] for s in seeds_ok])
                add(f'lead over the tuned RBF SVM, {tag}', series[(RBF, enc, q, name)]['lead'], r_['lead'])
            cats[(enc, q)] = outcome(st['s0-9'], st['s10-19'], st['s0-19'], ref[(enc, 's0-9')], ref[(enc, 's10-19')], ref[(enc, 's0-19')])
            add(f'outcome, {enc}, q={q}', dec['per_qubit_count'][enc][str(q)]['outcome'], cats[(enc, q)])
            same = sum(per[(enc, q, s)]['best_all_pick'] == units[(enc, q, s)]['best_pick'] for s in range(20) if (enc, q, s) in units)
            n = sum((enc, q, s) in units for s in range(20))
            add(f'units with the same best classical candidate, {enc}, q={q}', n, same, tol=0)
    # ---- the two descriptive tables of amendment 7 (not part of the rule), where the aggregation wrote them
    def lead_of(enc, q, s):
        if q <= 16:
            return stored[(enc, q, s)][0] - stored[(enc, q, s)][1]
        return units[(enc, q, s)]['q_acc'] - units[(enc, q, s)]['best_acc']
    gp = os.path.join(a.dir, 'growth_paired.csv')
    if os.path.exists(gp):
        with open(gp) as f:
            for r in csv.DictReader(f):
                enc, qa, qb, name = r['model'], int(r['q_earlier']), int(r['q_later']), r['seedset']
                d = np.asarray([lead_of(enc, qb, s) - lead_of(enc, qa, s) for s in dict(SETS)[name]])
                tag = f'{enc}, q={qa} to {qb}, {name}'
                add(f'paired growth of the lead, {tag}', r['difference'], float(d.mean()))
                add(f'paired growth, seeds up, {tag}', r['seeds_up'], int((d > 1e-12).sum()), tol=0)
                add(f'paired growth, seeds down, {tag}', r['seeds_down'], int((d < -1e-12).sum()), tol=0)
                add(f'paired growth, p two-sided, {tag}', r['p_two_sided_unadjusted'], flip_p(d))
    lp = os.path.join(a.dir, 'perceptron_ladder.csv')
    if os.path.exists(lp):
        with open(lp) as f:
            for r in csv.DictReader(f):
                if r['source'] != 'this run':
                    continue
                q = int(r['qubits'])
                gains, pats, nets, picked = [], [], [], 0
                for enc in (ENC if r['scope'] == 'both encoders' else [r['scope']]):
                    for s in range(20):
                        if (enc, q, s) not in units:
                            continue
                        p = part(enc, q, s, 'mlp_pca')          # the best CV accuracy up to each stage as the arm stored it
                        gains.append(float(p['mlp_pca_s3_cv_acc']) - float(p['mlp_pca_s2_cv_acc']))
                        pats.append(float(p['mlp_pca_pat']))
                        nets.append(str(p['mlp_pca_net']))
                        picked += int(units[(enc, q, s)]['best_pick'] == 'pca:mlp_widest_stage')
                tag = f"{r['scope']}, q={q}"
                add(f'perceptron, CV gain from stage 2 to stage 3, {tag}', r['cv_gain_stage_2_to_3'], float(np.mean(gains)))
                add(f'perceptron, share of picks at the longest patience, {tag}', r['share_pick_at_the_longest_patience'], float(np.mean(np.asarray(pats) == 400.0)))
                add(f'perceptron, share of picks in the largest networks, {tag}', r['share_pick_in_the_largest_networks'],
                    float(np.mean([n in ('1024-512', '512-256-128') for n in nets])))
                add(f'perceptron, units where it is the best classical model, {tag}', r['units_where_it_is_the_best_classical_model'], picked, tol=0)

    # ---- the tables of amendment 10: rows per unit, and the exact state vectors on a sample of pairs
    tp = os.path.join(a.dir, 'task_size.csv')
    if os.path.exists(tp):
        with open(tp) as f:
            for r in csv.DictReader(f):
                if r['source'] != 'this run':
                    continue
                enc, q = r['model'], int(r['q'])
                nt = [int(json.load(open(os.path.join(a.root, 'parts', 'build', f'{enc}_bsp_r2_q{q}_s{s}.json')))['n_train']) for s in range(20)]
                add(f'training rows, smallest unit, {enc}, q={q}', r['n_train_min'], min(nt), tol=0)
                add(f'training rows, largest unit, {enc}, q={q}', r['n_train_max'], max(nt), tol=0)
                add(f'dimension of the reduced features, {enc}, q={q}', r['dimension_of_the_reduced_features'], q, tol=0)
    vp = os.path.join(a.dir, 'sv_spot_check.csv')
    if os.path.exists(vp):
        sv_dir = os.path.join(os.path.dirname(a.root), 'svcheck', 'parts')
        with open(vp) as f:
            for r in csv.DictReader(f):
                d = json.load(open(os.path.join(sv_dir, f"{r['model']}_bsp_r2_q{r['q']}_s{r['seed']}.json")))
                tag = f"{r['model']}, q={r['q']}, seed {r['seed']}"
                add(f'state vectors on a sample of pairs, largest |difference| to the matrix product state, {tag}', r['max_abs_state_vector_vs_mps'], float(d['max_abs_state_vector_vs_mps']), tol=0)
                add(f'state vectors on a sample of pairs, within the tolerance, {tag}', r['within_tolerance'], int(float(d['max_abs_state_vector_vs_mps']) <= 1e-10), tol=0)
                add(f'state vectors on a sample of pairs, pairs, {tag}', r['n_pairs'], int(d['n_rows']) * (int(d['n_rows']) - 1) // 2, tol=0)
                add(f'state vectors on a sample of pairs, rounded entries that differ from the stored kernel, {tag}',
                    r['n_rounded_entries_differ_state_vector_vs_stored_kernel'], int(d['n_rounded_entries_differ_state_vector_vs_stored_kernel']), tol=0)

    order = ['GROWS', 'PERSISTS', 'SHRINKS', 'NO LEAD', 'REVERSED']
    heads = []
    for enc in ENC:
        if all((enc, q) in cats for q in (20, 24)):
            h = max((cats[(enc, 20)], cats[(enc, 24)]), key=order.index)
        else:
            h = None
        heads.append(h)
        add(f'headline, {enc}', dec['headline'][enc], h)
    both = None if None in heads else (heads[0] if heads[0] == heads[1] else 'MIXED: ' + '; '.join(f'{e}: {h}' for e, h in zip(ENC, heads)))
    add('headline, both encoders', dec['headline']['both encoders'], both)
    with open(os.path.join(a.dir, 'recount.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['item', 'tables', 'recount', 'agree'])
        w.writeheader()
        w.writerows(rows)
    n_ok = sum(r['agree'] for r in rows)
    print(f'recount: {n_ok} of {len(rows)} items agree')
    for r in rows:
        if not r['agree']:
            print('  DIFFERS:', r)


if __name__ == '__main__':
    main()
