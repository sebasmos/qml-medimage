#!/usr/bin/env python
"""
fp_recount.py -- results/2026-11_favourable_regime_fresh_patients: independent recount of the headline numbers.

Written from scratch: it imports nothing from fp_aggregate.py, fp_run.py or the aggregation code of the earlier
folders.  It starts from the part files: the per-fit rows (the three SVMs are selected again), the arm files of
every other candidate (CV and test accuracy as the fitting code wrote them), takes the best classical model again
by the first maximum, and recomputes the lead per encoder with its own sign-flip test (all 2^n sign patterns written
out), the adjusted p, the draws ahead, the lead by qubit count, the ratio to the stored lead and the stored range.
Then it compares with the tables of fp_aggregate.py.

  python fp_recount.py [--parts DIR] [--out .]     -> recount.csv, and "RECOUNT: all N numbers agree" or the list
"""
import argparse
import glob
import itertools
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
PARTS = '/orcd/pool/005/sebasmos/qfx_controls/fresh_patients/parts'
STORED = os.path.join(RES, '2026-11_favourable_regime_svm_converged', 'combined_per_seed.csv')
ENC = ['medsiglip-448-v2', 'rad-dino']
QS = [4, 6, 8, 11, 16]
# candidates in the order of the first maximum: (arm file, key of the CV accuracy, key of the test accuracy); None = an SVM selected here
ORDER = [('pca_logreg', 'k4_pca_logreg_cv_acc', 'k4_pca_logreg_acc'), ('SVM', 'rbf', 'cap'), ('orig_pca', 'pca_rf_cv_acc', 'pca_rf_acc'),
         ('orig_pca', 'pca_hgb_cv_acc', 'pca_hgb_acc'), ('orig_pca', 'pca_mlp_cv_acc', 'pca_mlp_acc'), ('full_logreg', 'k4_full_logreg_cv_acc', 'k4_full_logreg_acc'),
         ('full_rbf', 'k4_full_rbf_cv_acc', 'k4_full_rbf_acc'), ('orig_full', 'full_rf_cv_acc', 'full_rf_acc'), ('orig_full', 'full_hgb_cv_acc', 'full_hgb_acc'),
         ('orig_full', 'full_mlp_cv_acc', 'full_mlp_acc'), ('krr_rbf', 'krr_rbf_cv_acc', 'krr_rbf_acc'), ('pca_mlpw', 'pca_mlpw_cv_acc', 'pca_mlpw_acc'),
         ('pca_hgb_rt', 'pca_hgb_rt_cv_acc', 'pca_hgb_rt_acc'), ('full_mlpw', 'full_mlpw_cv_acc', 'full_mlpw_acc'), ('full_hgb_rt', 'full_hgb_rt_cv_acc', 'full_hgb_rt_acc'),
         ('SVM', 'rbf', 'nocap'), ('SVM', 'lin', 'nocap')]


def flip_p(d):
    d = np.asarray(d, dtype=np.float64)
    n = len(d)
    obs = abs(d.sum() / n)
    idx = np.arange(2 ** n, dtype=np.int64)
    signs = 1.0 - 2.0 * ((idx[:, None] >> np.arange(n)[None, :]) & 1)
    return float((np.abs(signs @ d) / n >= obs - 1e-12).sum()) / float(2 ** n)


def svm_pick(f, arm, mode):
    """(CV accuracy, test accuracy) of an SVM arm: mode cap = the stored cap; mode nocap = no cap, a fit that did not end
    within the limit replaced by the fit with the cap (selection A)."""
    g = f[f.arm == arm]
    cv = g[g.fold >= 0]
    cap, no = cv[cv['pass'] == 'cap'], cv[cv['pass'] == 'nocap']
    capd = {(int(c), int(k)): float(x) for c, k, x in zip(cap.ci, cap.fold, cap.acc)}
    nod = {(int(c), int(k)): (s, x) for c, k, s, x in zip(no.ci, no.fold, no.status, no.acc)}
    n = int(cap.ci.max()) + 1
    val = lambda ci, k: capd[(ci, k)] if (mode == 'cap' or nod[(ci, k)][0] != 'ok') else float(nod[(ci, k)][1])
    means = [np.average(np.array([[val(ci, k) for k in range(5)]]), axis=1)[0] for ci in range(n)]
    pick = int(np.argmax(np.array(means)))
    ref = g[(g.fold == -1) & (g.ci == pick)]
    r = ref[ref['pass'] == mode]
    if mode == 'nocap' and not (len(r) == 1 and r.iloc[0]['status'] == 'ok'):
        r = ref[ref['pass'] == 'cap']
    return float(means[pick]), float(r.iloc[0]['acc'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parts', default=PARTS)
    ap.add_argument('--out', default=HERE)
    a = ap.parse_args()
    rows = []
    for path in sorted(glob.glob(os.path.join(a.parts, 'fits', '*_d*.csv'))):
        name = os.path.basename(path)[:-4]
        enc, rest = name.split('_bsp_r2_q')
        q, d = rest.split('_d')
        f = pd.read_csv(path, dtype={'gamma': str, 'status': str}, float_precision='round_trip')
        arms = {}
        cand = []
        for arm, k1, k2 in ORDER:
            if arm == 'SVM':
                cand.append(svm_pick(f, k1, k2))
            else:
                if arm not in arms:
                    arms[arm] = json.load(open(os.path.join(a.parts, 'arms', f'{name}_{arm}.json')))
                cand.append((float(arms[arm][k1]), float(arms[arm][k2])))
        best = cand[int(np.argmax(np.array([c[0] for c in cand])))][1]
        rows.append({'model': enc, 'q': int(q), 'draw': int(d), 'q_acc': svm_pick(f, 'q', 'nocap')[1], 'best_acc': best})
    u = pd.DataFrame(rows)
    u['lead'] = u.q_acc - u.best_acc
    n_draws = u.draw.nunique()
    assert len(u) == 2 * 5 * n_draws and not u.duplicated(['model', 'q', 'draw']).any(), f'{len(u)} units for {n_draws} draws'
    st = pd.read_csv(STORED, float_precision='round_trip')
    st['lead'] = st.q_A_acc - st.best_all_acc
    out = []

    def check(name, mine, theirs, tol=1e-12):
        out.append({'quantity': name, 'recount': mine, 'aggregate': theirs, 'agree': int(abs(float(mine) - float(theirs)) <= tol)})
    con = pd.read_csv(os.path.join(a.out, 'contrasts.csv'))
    bq = pd.read_csv(os.path.join(a.out, 'by_q.csv'))
    for enc in ENC:
        g = u[u.model == enc]
        d = g.groupby('draw').lead.mean().sort_index().to_numpy()
        t = con[con.model == enc].iloc[0]
        p = flip_p(d)
        check(f'lead over the best classical model, {enc}', d.mean(), t.lead_mean)
        check(f'two-sided sign-flip p, {enc}', p, t.p_two_sided)
        check(f'adjusted p (two encoders), {enc}', min(1.0, 2 * p), t.p_adjusted_two_encoders)
        check(f'draws ahead, {enc}', int((d > 1e-12).sum()), t.draws_ahead)
        check(f'draws behind, {enc}', int((d < -1e-12).sum()), t.draws_behind)
        s = st[st.model == enc].groupby('seed').lead.mean().to_numpy()
        check(f'ratio to the stored 20-seed lead, {enc}', d.mean() / s.mean(), t.ratio_to_the_stored_lead)
        means = np.array([s[list(c)].mean() for c in itertools.combinations(range(20), len(d))])
        check(f'stored range, lower end, {enc}', float(np.quantile(means, 0.025)), t.stored_range_low)
        check(f'stored range, upper end, {enc}', float(np.quantile(means, 0.975)), t.stored_range_high)
        for q in QS:
            dq = g[g.q == q].sort_values('draw').lead.to_numpy()
            tq = bq[(bq.model == enc) & (bq.q == q)].iloc[0]
            check(f'lead at {q} qubits, {enc}', dq.mean(), tq.lead_mean)
            check(f'draws ahead at {q} qubits, {enc}', int((dq > 1e-12).sum()), tq.draws_ahead)
    out = pd.DataFrame(out)
    out.to_csv(os.path.join(a.out, 'recount.csv'), index=False)
    bad = out[out.agree == 0]
    if len(bad):
        print(bad.to_string(index=False))
        print(f'RECOUNT: {len(bad)} of {len(out)} numbers DIFFER')
        raise SystemExit(1)
    print(f'RECOUNT: all {len(out)} numbers agree')


if __name__ == '__main__':
    main()
