#!/usr/bin/env python
"""
svc_recount.py -- results/2026-11_favourable_regime_svm_converged: independent recount of the headline numbers.

Written from scratch: it imports nothing from svc_aggregate.py, svc_combined.py, svc_run.py or the aggregation code
of the earlier folders.  It starts from the per-fit part files (one row per fit), selects the pick of every arm
again, recounts the fits at the cap, and recomputes the leads with its own sign-flip test (all 2^n sign patterns
written out).  Then it compares with the tables that svc_aggregate.py and svc_combined.py wrote.

  python svc_recount.py [--parts DIR] [--out .]        -> recount.csv, and "RECOUNT: all N numbers agree" or the list

Inputs besides the part files: the tracked per-unit aggregates of the comparators run (CV and test accuracy of
the stored classical candidates) and, for the combined table, the per-unit stage parts of the perceptron folder.
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
PARTS = '/orcd/pool/005/sebasmos/qfx_controls/svm_converged/parts'
CMP_PER_SEED = os.path.join(RES, '2026-11_favourable_regime_comparators', 'per_seed.csv')
MLP_PARTS = os.path.join(RES, '2026-11_favourable_regime_comparators_mlp', 'parts', 'unit')
ENC = ['medsiglip-448-v2', 'rad-dino']
SETS = [('s0-9', list(range(0, 10))), ('s10-19', list(range(10, 20))), ('s0-19', list(range(0, 20)))]
TEN = ['k5_pca_logreg', 'k5_rbf', 'stored_pca_rf', 'stored_pca_hgb', 'stored_pca_mlp', 'k5_full_logreg', 'k5_full_rbf', 'stored_full_rf', 'stored_full_hgb',
       'stored_full_mlp']
FIVE = ['krr_rbf', 'pca_mlp_rt', 'pca_hgb_rt', 'full_mlp_rt', 'full_hgb_rt']


def flip_p(d):
    """Exact two-sided sign-flip p of the mean: share of the 2^n sign patterns whose |mean| reaches the observed one."""
    d = np.asarray(d, dtype=np.float64)
    n = len(d)
    obs = abs(d.sum() / n)
    count = 0
    for start in range(0, 2 ** n, 2 ** 16):
        idx = np.arange(start, min(start + 2 ** 16, 2 ** n), dtype=np.int64)
        signs = 1.0 - 2.0 * ((idx[:, None] >> np.arange(n)[None, :]) & 1)
        count += int((np.abs(signs @ d) / n >= obs - 1e-12).sum())
    return count / float(2 ** n)


def unit_from_fits(path):
    """Selection A of RUNBOOK section 4 for the three arms of one unit, from its per-fit rows."""
    f = pd.read_csv(path, dtype={'gamma': str, 'status': str}, float_precision='round_trip')
    out = {}
    for arm in ['q', 'rbf', 'lin']:
        g = f[f.arm == arm]
        cv = g[g.fold >= 0]
        cap = cv[cv['pass'] == 'cap']
        no = cv[cv['pass'] == 'nocap']
        capd = {(int(c), int(f)): float(x) for c, f, x in zip(cap.ci, cap.fold, cap.acc)}
        nod = {(int(c), int(f)): (s_, x) for c, f, s_, x in zip(no.ci, no.fold, no.status, no.acc)}
        n_cand = int(cap.ci.max()) + 1
        assert len(capd) == 5 * n_cand and len(nod) == 5 * n_cand, 'a CV fit is missing'
        means = []
        for ci in range(n_cand):
            vals = []
            for fold in range(5):
                status, acc = nod[(ci, fold)]
                vals.append(float(acc) if status == 'ok' else capd[(ci, fold)])
            means.append(np.average(np.array([vals]), axis=1)[0])
        pick = int(np.argmax(np.array(means)))
        ref = g[(g.fold == -1) & (g.ci == pick)]
        r_no = ref[ref['pass'] == 'nocap']
        if len(r_no) == 1 and r_no.iloc[0]['status'] == 'ok':
            acc = float(r_no.iloc[0]['acc'])
        else:
            acc = float(ref[ref['pass'] == 'cap'].iloc[0]['acc'])
        out.update({f'{arm}_acc': acc, f'{arm}_cv': float(means[pick]), f'{arm}_pick': pick,
                    f'{arm}_n_cv': int(len(cap)), f'{arm}_n_cap_hit': int((cap.hit_cap == 1).sum()),
                    f'{arm}_n_nocap_ended': int((no.status == 'ok').sum()), f'{arm}_n_nocap_not_ended': int((no.status != 'ok').sum()),
                    f'{arm}_refit_ended': int(len(r_no) == 1 and r_no.iloc[0]['status'] == 'ok')})
    return out


def best_of(row, cols):
    """First maximum of the CV accuracy over the candidate columns, in their order."""
    cv = [row[c + '_cv_acc'] for c in cols]
    j = int(np.argmax(np.array(cv, dtype=np.float64)))
    c = cols[j]
    return row[c + '_acc'], c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parts', default=PARTS)
    ap.add_argument('--out', default=HERE)
    a = ap.parse_args()
    rows = []
    for path in sorted(glob.glob(os.path.join(a.parts, 'fits', '*.csv'))):
        name = os.path.basename(path)[:-4]
        enc, rest = name.split('_bsp_r2_q')
        q, seed = rest.split('_s')
        r = {'model': enc, 'q': int(q), 'seed': int(seed)}
        r.update(unit_from_fits(path))
        rows.append(r)
    u = pd.DataFrame(rows)
    assert len(u) == 200 and not u.duplicated(['model', 'q', 'seed']).any(), f'{len(u)} units'
    st = pd.read_csv(CMP_PER_SEED, float_precision='round_trip')
    u = u.merge(st[['model', 'q', 'seed'] + [c + s for c in TEN + FIVE for s in ('_cv_acc', '_acc')]], on=['model', 'q', 'seed'], validate='one_to_one')
    u['rbfc_cv_acc'], u['rbfc_acc'], u['linc_cv_acc'], u['linc_acc'] = u.rbf_cv, u.rbf_acc, u.lin_cv, u.lin_acc
    pool_c = TEN + FIVE + ['rbfc', 'linc']
    b = [best_of(r, pool_c) for _, r in u.iterrows()]
    u['best_acc'] = [x[0] for x in b]
    # combined table: the perceptron at its widest stage, from the stage parts of the perceptron folder
    comb = json.load(open(os.path.join(a.out, 'combined.json'))) if os.path.exists(os.path.join(a.out, 'combined.json')) else None
    if comb is not None:
        K, folder = int(comb['perceptron_widest_stage']), comb['perceptron_parts_folder']
        m = []
        for _, r in u.iterrows():
            p = pd.read_csv(os.path.join(folder, f'{r.model}_bsp_r2_q{r.q}_s{r.seed}_k{K}.csv'), float_precision='round_trip').iloc[0]
            m.append({'mlpw_pca_cv_acc': float(p.pca_cv_acc), 'mlpw_pca_acc': float(p.pca_acc), 'mlpw_full_cv_acc': float(p.full_cv_acc), 'mlpw_full_acc': float(p.full_acc)})
        u = pd.concat([u, pd.DataFrame(m)], axis=1)
        pool_all = TEN + FIVE + ['mlpw_pca', 'mlpw_full', 'rbfc', 'linc']
        b = [best_of(r, pool_all) for _, r in u.iterrows()]
        u['best_all_acc'] = [x[0] for x in b]

    def lead(col, enc, seeds):
        g = u[(u.model == enc) & (u.seed.isin(seeds))]
        d = (g.groupby('seed').q_acc.mean() - g.groupby('seed')[col].mean()).to_numpy()
        p = flip_p(d)
        return float(d.mean()), min(1.0, 12.0 * p), int((d > 1e-12).sum())

    out = []

    def check(name, mine, theirs, tol=1e-12):
        ok = (abs(float(mine) - float(theirs)) <= tol)
        out.append({'quantity': name, 'recount': mine, 'aggregate': theirs, 'agree': int(ok)})

    con = pd.read_csv(os.path.join(a.out, 'contrasts.csv'))
    con = con[con.selection == 'A (the rule)']
    for enc in ENC:
        for ss, seeds in SETS:
            for col, c2, lab in [('rbf_acc', 'rbf_A', 'RBF SVM with no cap'), ('lin_acc', 'lin_A', 'linear SVM with no cap'), ('best_acc', 'best_A', 'best classical model')]:
                d, pa, w = lead(col, enc, seeds)
                t = con[(con.model == enc) & (con.seedset == ss) & (con.comparator_column == c2)].iloc[0]
                check(f'lead over the {lab}, {enc}, {ss}', d, t.delta_mean)
                check(f'adjusted p, {lab}, {enc}, {ss}', pa, t.p_adjusted)
                check(f'seeds ahead, {lab}, {enc}, {ss}', w, t.wins)
    cc = pd.read_csv(os.path.join(a.out, 'cap_counts.csv'))
    cc = cc[cc.scope == 'both encoders'].set_index('arm')
    for arm, lab in [('q', 'quantum SVM'), ('rbf', 'RBF SVM'), ('lin', 'linear SVM')]:
        check(f'{lab}: CV fits', int(u[f'{arm}_n_cv'].sum()), cc.loc[lab, 'cv_fits'])
        check(f'{lab}: CV fits at the cap, this run', int(u[f'{arm}_n_cap_hit'].sum()), cc.loc[lab, 'this_run_cv_fits_at_the_cap'])
        check(f'{lab}: CV fits with no cap that ended within the limit', int(u[f'{arm}_n_nocap_ended'].sum()), cc.loc[lab, 'no_cap_cv_fits_ended_within_the_limit'])
        check(f'{lab}: CV fits with no cap that did not end within the limit', int(u[f'{arm}_n_nocap_not_ended'].sum()), cc.loc[lab, 'no_cap_cv_fits_not_ended_within_the_limit'])
        check(f'{lab}: scored fits with no cap that ended within the limit', int(u[f'{arm}_refit_ended'].sum()), cc.loc[lab, 'no_cap_scored_fits_ended_within_the_limit'])
    # the stored counts, straight from the tracked table of the second widening
    w2 = pd.read_csv(os.path.join(RES, '2026-11_favourable_regime_widegrid2', 'per_seed.csv'))
    for arm, lab, n_c in [('q', 'quantum SVM', 15), ('rbf', 'RBF SVM', 15), ('lin', 'linear SVM', 13)]:
        tot = sum(sum(int(x) for x in str(s).split(';')[:n_c]) for s in w2[f'{arm}_cv_capped_by_C'])
        check(f'{lab}: stored CV fits at the cap (stage 5 grid)', tot, cc.loc[lab, 'stored_cv_fits_at_the_cap'])
        check(f'{lab}: stored scored fits at the cap', int(w2[f'k5_{arm}_pick_capped'].sum()), cc.loc[lab, 'stored_scored_fits_at_the_cap'])
    if comb is not None:
        cb = pd.read_csv(os.path.join(a.out, 'combined_contrasts.csv'))
        for enc in ENC:
            for ss, seeds in SETS:
                d, pa, w = lead('best_all_acc', enc, seeds)
                t = cb[(cb.model == enc) & (cb.seedset == ss)].iloc[0]
                check(f'combined table: lead over the best classical model of the fully enlarged set, {enc}, {ss}', d, t.delta_mean)
                check(f'combined table: adjusted p, {enc}, {ss}', pa, t.p_adjusted)
                check(f'combined table: seeds ahead, {enc}, {ss}', w, t.wins)
        bq = pd.read_csv(os.path.join(a.out, 'combined_by_q.csv'))
        for enc in ENC:
            for q in [4, 6, 8, 11, 16]:
                g = u[(u.model == enc) & (u.q == q)].sort_values('seed')
                t = bq[(bq.model == enc) & (bq.q == q)].iloc[0]
                check(f'combined table: lead at {q} qubits, {enc}', float((g.q_acc - g.best_all_acc).mean()), t.lead_over_the_best_classical_model)
    out = pd.DataFrame(out)
    out.to_csv(os.path.join(a.out, 'recount.csv'), index=False)
    bad = out[out.agree == 0]
    if len(bad):
        print(bad.to_string(index=False))
        print(f'RECOUNT: {len(bad)} of {len(out)} numbers DIFFER')
        raise SystemExit(1)
    print(f'RECOUNT: all {len(out)} numbers agree' + ('' if comb is not None else ' (combined table not present yet)'))


if __name__ == '__main__':
    main()
