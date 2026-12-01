#!/usr/bin/env python
"""
s4_recount.py -- results/2026-11_favourable_regime_comparators_mlp_stage4_subset: independent recount.

Written from scratch: it imports nothing from s4_aggregate.py, the SVM folder's scripts, mlx_grid.py or the stored
qcp_*.py files.  It starts from the per-unit part files of stage 4 and stage 3 (the pick and its CV and test
accuracy), the per-fit part files of the SVM folder (to select the quantum SVM, the RBF SVM and the linear SVM with
no cap again) and the tracked per-unit table of the comparators run, and recomputes: the change of the perceptron,
the edge shares at stage 4, the lead with 19 and with 20 candidates per encoder and pooled, and the two ratios of
the escalation rule.  Then it compares with the tables of s4_aggregate.py.

  python s4_recount.py [--parts DIR] [--out .]     -> recount.csv, and "RECOUNT: all N numbers agree" or the list
"""
import argparse
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
PARTS = '/orcd/pool/005/sebasmos/qfx_controls/mlp_stage4/parts'
SVM_FITS = '/orcd/pool/005/sebasmos/qfx_controls/svm_converged/parts/fits'
CMP_PER_SEED = os.path.join(RES, '2026-11_favourable_regime_comparators', 'per_seed.csv')
ENC = ['medsiglip-448-v2', 'rad-dino']
SEEDS = [0, 1, 10, 11]
QS = [4, 6, 8, 11, 16]
TEN = ['k5_pca_logreg', 'k5_rbf', 'stored_pca_rf', 'stored_pca_hgb', 'stored_pca_mlp', 'k5_full_logreg', 'k5_full_rbf', 'stored_full_rf', 'stored_full_hgb',
       'stored_full_mlp']
FIVE = ['krr_rbf', 'pca_mlp_rt', 'pca_hgb_rt', 'full_mlp_rt', 'full_hgb_rt']
# the grid of stage 4, typed in again: value sets at its two ends (RUNBOOK section 3)
ENDS4 = {'alpha (L2 penalty)': ('alpha', [0.0], [10.0]), 'hidden layers': ('net', ['256-128'], ['1280-640', '640-320-160']),
         'initial learning rate': ('lr', [1e-4], [1e-1]), 'patience of the early stopping (epochs)': ('pat', [10], [800])}
T3 = 3.182446305284263


def svm_pick(path, arm):
    """Selection A of the SVM folder for one arm of one unit, from its per-fit rows: (CV accuracy, test accuracy)."""
    f = pd.read_csv(path, dtype={'gamma': str, 'status': str}, float_precision='round_trip')
    g = f[f.arm == arm]
    cv = g[g.fold >= 0]
    cap, no = cv[cv['pass'] == 'cap'], cv[cv['pass'] == 'nocap']
    capd = {(int(c), int(k)): float(x) for c, k, x in zip(cap.ci, cap.fold, cap.acc)}
    nod = {(int(c), int(k)): (s, x) for c, k, s, x in zip(no.ci, no.fold, no.status, no.acc)}
    n = int(cap.ci.max()) + 1
    means = [np.average(np.array([[float(nod[(ci, k)][1]) if nod[(ci, k)][0] == 'ok' else capd[(ci, k)] for k in range(5)]]), axis=1)[0] for ci in range(n)]
    pick = int(np.argmax(np.array(means)))
    ref = g[(g.fold == -1) & (g.ci == pick)]
    r = ref[ref['pass'] == 'nocap']
    acc = float(r.iloc[0]['acc']) if len(r) == 1 and r.iloc[0]['status'] == 'ok' else float(ref[ref['pass'] == 'cap'].iloc[0]['acc'])
    return float(means[pick]), acc


def near(a, values):
    return any((v == 0 and float(a) == 0) or (v != 0 and abs(float(a) / v - 1.0) < 1e-9) for v in values)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parts', default=PARTS)
    ap.add_argument('--out', default=HERE)
    a = ap.parse_args()
    st = pd.read_csv(CMP_PER_SEED, float_precision='round_trip')
    rows = []
    for enc in ENC:
        for q in QS:
            for seed in SEEDS:
                name = f'{enc}_bsp_r2_q{q}_s{seed}'
                p3 = pd.read_csv(os.path.join(a.parts, 'unit', name + '_k3.csv'), dtype={'pca_net': str}, float_precision='round_trip').iloc[0]
                p4 = pd.read_csv(os.path.join(a.parts, 'unit', name + '_k4.csv'), dtype={'pca_net': str}, float_precision='round_trip').iloc[0]
                s = st[(st.model == enc) & (st.q == q) & (st.seed == seed)].iloc[0]
                r = {'model': enc, 'q': q, 'seed': seed, 'c3': float(p3.pca_cv_acc), 'a3': float(p3.pca_acc), 'c4': float(p4.pca_cv_acc), 'a4': float(p4.pca_acc),
                     'alpha': float(p4.pca_alpha), 'net': str(p4.pca_net), 'lr': float(p4.pca_lr), 'pat': int(p4.pca_pat)}
                fits = os.path.join(SVM_FITS, name + '.csv')
                _, r['q'+'_acc'] = svm_pick(fits, 'q')
                rc, ra = svm_pick(fits, 'rbf')
                lc, la = svm_pick(fits, 'lin')
                cand = [(float(s[c + '_cv_acc']), float(s[c + '_acc'])) for c in TEN + FIVE] + [(float(p3.pca_cv_acc), float(p3.pca_acc)), (float(p3.full_cv_acc), float(p3.full_acc))]
                c19 = cand + [(rc, ra), (lc, la)]
                c20 = cand + [(float(p4.pca_cv_acc), float(p4.pca_acc)), (rc, ra), (lc, la)]
                r['best19'] = c19[int(np.argmax(np.array([x[0] for x in c19])))][1]
                r['best20'] = c20[int(np.argmax(np.array([x[0] for x in c20])))][1]
                rows.append(r)
    u = pd.DataFrame(rows)
    assert len(u) == 40
    u['lead19'], u['lead20'] = u.q_acc - u.best19, u.q_acc - u.best20
    out = []

    def check(name, mine, theirs, tol=1e-12):
        out.append({'quantity': name, 'recount': mine, 'aggregate': theirs, 'agree': int(abs(float(mine) - float(theirs)) <= tol)})

    def seeds_of(g, col):
        return g.groupby('seed')[col].mean().reindex(SEEDS).to_numpy()

    def ci(d):
        h = T3 * d.std(ddof=1) / 2.0
        return d.mean() - h, d.mean() + h
    pc = pd.read_csv(os.path.join(a.out, 'perceptron_change.csv'))
    ld = pd.read_csv(os.path.join(a.out, 'lead.csv'))
    es = pd.read_csv(os.path.join(a.out, 'edge_shares.csv'))
    dec_ratio = {}
    for scope, g in [(e, u[u.model == e]) for e in ENC] + [('both encoders', u)]:
        for col3, col4, qn in [('c3', 'c4', 'CV accuracy'), ('a3', 'a4', 'test accuracy')]:
            d = seeds_of(g, col4) - seeds_of(g, col3)
            t = pc[(pc.scope == scope) & pc.quantity.str.contains(qn)].iloc[0]
            check(f'perceptron, {qn}, stage 4 minus stage 3, {scope}: mean', d.mean(), t['mean'])
            check(f'perceptron, {qn}, stage 4 minus stage 3, {scope}: lower end of the interval', ci(d)[0], t.ci95_low)
            check(f'perceptron, {qn}, stage 4 minus stage 3, {scope}: upper end of the interval', ci(d)[1], t.ci95_high)
        for col, nm in [('lead19', '19 candidates (stage-3 perceptron)'), ('lead20', '20 candidates (stage-4 perceptron added)')]:
            d = seeds_of(g, col)
            t = ld[(ld.scope == scope) & (ld.lead_over_the_best_classical_model_of == nm)].iloc[0]
            check(f'lead, {nm}, {scope}: mean', d.mean(), t['mean'])
            check(f'lead, {nm}, {scope}: lower end of the interval', ci(d)[0], t.ci95_low)
            check(f'lead, {nm}, {scope}: seeds ahead', int((d > 1e-12).sum()), t.seeds_above_zero)
        dec_ratio[scope] = seeds_of(g, 'lead20').mean() / seeds_of(g, 'lead19').mean()
        e4 = es[es.set == f'stage 4, {scope}']
        for hp, (ax, lo, hi) in ENDS4.items():
            for side, vals in [('lower', lo), ('upper', hi)]:
                share = float(np.mean([(str(v) in vals) if ax == 'net' else (int(v) in vals) if ax == 'pat' else near(v, vals) for v in g[ax]]))
                t = e4[(e4.hyperparameter == hp) & (e4.side == side)].iloc[0]
                check(f'edge share at stage 4, {scope}, {hp}, {side} end', share, t.share_of_units_with_the_pick_there)
    import json
    dec = json.load(open(os.path.join(a.out, 'decision.json')))
    for e in ENC:
        check(f'ratio of the escalation rule, {e}', dec_ratio[e], dec['ratio_20_over_19'][e])
    check('escalation (1 = stage 4 on all 200 units)', int(any(dec_ratio[e] < 0.75 for e in ENC)), int(dec['escalate_to_all_200_units']))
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
