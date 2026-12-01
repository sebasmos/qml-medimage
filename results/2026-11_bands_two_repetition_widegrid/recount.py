#!/usr/bin/env python
"""recount.py: independent recount of the headline numbers of the wide-grid refit of the two-repetition band cells.

Written from scratch. It imports nothing from analyze.py and nothing from any stored analysis script: it reads the
per-unit files of this run (aggregate rows and per-row test predictions, on the cluster) and the per-unit files of the
classical candidates of results/2026-11_bands_tuned_quantum, and recomputes, in F1, for both preprocessing arms and
for seeds 0 to 9 and seeds 10 to 19:
  the 20 families: mean difference, exact sign-flip p, Holm inside the group, two-level patient-cluster bootstrap
  90 percent interval, the verdict and the word (ahead, level, behind, not settled)
  the counts of cells by word (Holm inside the family), the word of rule L for W-rbf and W-pool, rule P
  the shares of inner-CV picks on the edges of the wide grids
and compares each with the tables written by analyze.py (recount_check.csv). Exit code 1 if anything disagrees.
Model names are those of the per-unit files (q_* is the two-repetition map; analyze.py renames them r2_*).
Aggregates only are written and printed.
"""
import itertools
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get('QFL_D2_ROOT', '/orcd/pool/005/sebasmos/qfl_two_rep/d2')
REP_UNITS, REP_STORE = '/orcd/pool/005/sebasmos/qtq_bands_tuned/units', '/orcd/pool/005/sebasmos/data_private/bands_tunedq'
ENC, QS, CAND = ['medsiglip-v2', 'rad-dino', 'vit-b32-timm'], [4, 6, 8, 11, 16], ['logreg', 'svm_rbf', 'rf', 'hgb', 'mlp']
PREPS = ['train_only', 'transductive']
SETS = {'s0_9': list(range(10)), 's10_19': list(range(10, 20))}
GROUPS = {'wide headline': [('W-rbf', 'q_wide', 'rbf_wide'), ('DW-q', 'q_wide', 'q_rep'), ('DW-rbf', 'rbf_wide', 'rbf_rep')],
          'wide secondary': [('R-rbf', 'q_rep', 'rbf_rep'), ('Wq-rep', 'q_wide', 'rbf_rep'), ('U-rbfw', 'qsvm_bal', 'rbf_wide'), ('U025-rbfw', 'qsvm_bal_b0.25', 'rbf_wide'),
                             ('W-pool', 'q_wide', '*ten')],
          'band B': [('B1', 'qsvm_bal', 'svm_linear_bal'), ('B2', 'qsvm_bal', 'svm_rbf_bal'), ('B3', 'qsvm_bal', 'rbf_rep'),
                     ('B4', 'q_rep', 'svm_linear_bal'), ('B5', 'q_rep', 'svm_rbf_bal'), ('B6', 'q_rep', 'rbf_rep')],
          'band C': [('C1-pca', 'qsvm_bal', '*pca'), ('C1-full', 'qsvm_bal', '*full'), ('C1-pooled', 'qsvm_bal', '*ten'),
                     ('Ct-pca', 'q_rep', '*pca'), ('Ct-full', 'q_rep', '*full'), ('Ct-pooled', 'q_rep', '*ten')]}
RENAME = {'q_wide': 'r2_wide', 'q_rep': 'r2_rep', 'qsvm_bal': 'r2_C1'}
DRAWS, TOL = 2000, 1e-9


def exact_p(d):
    d = np.asarray(d, float)
    obs, hits = abs(d.mean()), 0
    for signs in itertools.product((1.0, -1.0), repeat=len(d)):
        hits += abs(float(np.dot(signs, d)) / len(d)) >= obs - 1e-12
    return hits / 2 ** len(d)


def holm_adjust(ps):
    order = sorted(range(len(ps)), key=lambda i: (ps[i], i))
    adj, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(ps) - rank) * ps[i])
        adj[i] = min(1.0, running)
    return adj


def f1_draws(y, pred, Wm):
    y, pred = y.astype(bool), pred.astype(bool)
    tp, fp, fn = Wm @ (y & pred).astype(float), Wm @ (~y & pred).astype(float), Wm @ (y & ~pred).astype(float)
    den = 2 * tp + fp + fn
    return np.where(den > 0, 2 * tp / np.where(den > 0, den, 1.0), 0.0)


def f1_point(y, pred):
    y, pred = y.astype(bool), pred.astype(bool)
    tp, fp, fn = int((y & pred).sum()), int((~y & pred).sum()), int((y & ~pred).sum())
    return 0.0 if 2 * tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn)


def interval(D, G):
    two = np.array([D[G[r], r].mean() for r in range(D.shape[1])])
    return float(np.percentile(two, 5)), float(np.percentile(two, 95))


def recount(tag, prep):
    seeds = SETS[tag]
    w, p = os.path.join(ROOT, 'work', 'units', prep), os.path.join(ROOT, 'private', prep)
    subj = set()
    for m in ENC:
        for s in seeds:
            subj.update(np.load(os.path.join(p, f'{m}_q{QS[0]}_s{s}.npz'))['subject'].tolist())
    subj = np.array(sorted(subj))
    rng = np.random.RandomState(0)
    Cw = rng.multinomial(len(subj), np.ones(len(subj)) / len(subj), size=DRAWS).astype(np.float64)
    G = rng.randint(0, len(seeds), size=(DRAWS, len(seeds)))
    fams = [f for g in GROUPS.values() for f in g]
    cell = {(f[0], m, q): ([], []) for f in fams for m in ENC for q in QS}
    edges = []
    for m in ENC:
        for s in seeds:
            fz = np.load(os.path.join(REP_STORE, 'full', f'{m}_s{s}.npz'))
            fr = pd.read_csv(os.path.join(REP_UNITS, 'full', f'{m}_s{s}.csv')).set_index('classifier')
            for q in QS:
                unit = pd.read_csv(os.path.join(w, f'{m}_q{q}_s{s}.csv')).set_index('classifier')
                z = np.load(os.path.join(p, f'{m}_q{q}_s{s}.npz'))
                pz = np.load(os.path.join(REP_STORE, prep, f'{m}_q{q}_s{s}.npz'))
                pr = pd.read_csv(os.path.join(REP_UNITS, prep, f'{m}_q{q}_s{s}.csv')).set_index('classifier')
                y = z['y']
                assert np.array_equal(z['subject'], pz['subject']) and np.array_equal(z['subject'], fz['subject']) and np.array_equal(y, pz['y']) and np.array_equal(y, fz['y'])
                Wm = Cw[:, np.searchsorted(subj, z['subject'])]
                pca = [(float(pr.loc['pca:' + c, 'cv_f1']), pz['pred_pca:' + c]) for c in CAND]
                full = [(float(fr.loc['full:' + c, 'cv_f1']), fz['pred_full:' + c]) for c in CAND]

                def first_best(lst):
                    best = lst[0]
                    for x in lst[1:]:
                        if x[0] > best[0]:
                            best = x
                    return best[1]

                pick = {'*pca': first_best(pca), '*full': first_best(full), '*ten': first_best(pca + full)}
                cache = {}

                def both(name):
                    if name not in cache:
                        pred = pick[name] if name.startswith('*') else z['pred_' + name]
                        if not name.startswith('*'):
                            assert abs(f1_point(y, pred) - float(unit.loc[name, 'test_f1'])) < 1e-12
                        cache[name] = (f1_point(y, pred), f1_draws(y, pred, Wm))
                    return cache[name]

                for fam, a, b in fams:
                    (pa, da), (pb, db) = both(a), both(b)
                    cell[(fam, m, q)][0].append(pa - pb)
                    cell[(fam, m, q)][1].append(da - db)
                for clf in ('q_wide', 'rbf_wide'):
                    r = unit.loc[clf]
                    edges.append(dict(classifier=clf, C=float(r.C), bw=float(r.bw), scale=float(r.gamma_scale)))
    rows, crow = [], []
    for grp, lst in GROUPS.items():
        fr_rows = []
        for fam, a, b in lst:
            d = np.mean([np.array(cell[(fam, m, q)][0]) for m in ENC for q in QS], axis=0)
            D = np.mean([np.array(cell[(fam, m, q)][1]) for m in ENC for q in QS], axis=0)
            lo, hi = interval(D, G)
            fr_rows.append(dict(seeds_set=tag, prep=prep, group=grp, family=fam, mean_delta=float(d.mean()), p=exact_p(d), lo=lo, hi=hi))
            cp, cinfo = [], []
            for m in ENC:
                for q in QS:
                    dd, DD = np.array(cell[(fam, m, q)][0]), np.array(cell[(fam, m, q)][1])
                    l2, h2 = interval(DD, G)
                    cp.append(exact_p(dd)); cinfo.append((float(dd.mean()), l2, h2))
            words = []
            for a_p, (dm, l2, h2) in zip(holm_adjust(cp), cinfo):
                words.append('ahead' if (a_p < 0.05 and dm > 0) else 'behind' if (a_p < 0.05 and dm < 0) else 'level' if (l2 > -0.01 and h2 < 0.01) else 'not settled')
            crow.append(dict(seeds_set=tag, prep=prep, family=fam, **{wd.replace(' ', '_'): words.count(wd) for wd in ('ahead', 'level', 'behind', 'not settled')}))
        for r, a_p in zip(fr_rows, holm_adjust([r['p'] for r in fr_rows])):
            r['p_adj'] = a_p
            r['verdict'] = 'ahead' if (a_p < 0.05 and r['lo'] > 0) else 'behind' if (a_p < 0.05 and r['hi'] < 0) else 'not separated'
            r['word'] = r['verdict'] if r['verdict'] != 'not separated' else ('level' if (r['lo'] > -0.01 and r['hi'] < 0.01) else 'not settled')
        rows += fr_rows
    return pd.DataFrame(rows), pd.DataFrame(crow), pd.DataFrame(edges)


def main():
    checks = []

    def check(item, mine, table, numeric=True):
        ok = (abs(float(mine) - float(table)) < TOL) if numeric else (str(mine) == str(table))
        checks.append(dict(item=item, recount=mine, table=table, agree=bool(ok)))

    FL = pd.concat([pd.read_csv(os.path.join(HERE, f)) for f in ('family_level.csv', 'stored_families_level.csv')], ignore_index=True)
    CN, ES, RD = pd.read_csv(os.path.join(HERE, 'counts.csv')), pd.read_csv(os.path.join(HERE, 'edge_shares.csv')), pd.read_csv(os.path.join(HERE, 'reading.csv'))
    word, verdict = {}, {}
    for tag in SETS:
        for prep in PREPS:
            R, Cc, E = recount(tag, prep)
            for r in R.itertuples():
                t = FL[(FL.seeds_set == tag) & (FL.prep == prep) & (FL.metric == 'f1') & (FL.family == r.family)].iloc[0]
                key = f'{tag} | {prep} | {r.family}'
                for what, a, b in (('difference', r.mean_delta, t.mean_delta), ('sign-flip p', r.p, t.p_signflip_two_sided), ('adjusted p', r.p_adj, t.p_holm),
                                   ('interval low', r.lo, t.two_lo90), ('interval high', r.hi, t.two_hi90)):
                    check(f'{key} | {what}', a, b)
                check(f'{key} | verdict', r.verdict, t.verdict, numeric=False)
                check(f'{key} | word', r.word, t.word, numeric=False)
                word[(tag, prep, r.family)], verdict[(tag, prep, r.family)] = r.word, r.verdict
            for r in Cc.itertuples():
                t = CN[(CN.seeds_set == tag) & (CN.prep == prep) & (CN.metric == 'f1') & (CN.family == r.family)].iloc[0]
                for wd, col, n in (('ahead', 'cells_ahead', r.ahead), ('level', 'cells_level', r.level), ('behind', 'cells_behind', r.behind), ('not settled', 'cells_not_settled', r.not_settled)):
                    check(f'{tag} | {prep} | {r.family} | cells {wd}', int(n), int(t[col]))
            for clf, arm in (('q_wide', 'quantum'), ('rbf_wide', 'rbf')):
                g = E[E.classifier == clf]
                lo = np.full(len(g), 0.0625) if arm == 'quantum' else np.minimum(g.scale, 1e-05)
                hi = np.full(len(g), 2.0) if arm == 'quantum' else np.maximum(g.scale, 1.0)
                for axis, side, hit in (('C', 'low', np.isclose(g.C, 0.01)), ('C', 'high', np.isclose(g.C, 10000.0)),
                                        ('bandwidth', 'low', np.isclose(g.bw, lo, rtol=1e-12, atol=0)), ('bandwidth', 'high', np.isclose(g.bw, hi, rtol=1e-12, atol=0))):
                    t = ES[(ES.seeds_set == tag) & (ES.prep == prep) & (ES.arm == arm) & (ES.grid == 'wide') & (ES.axis == axis) & (ES.side == side)].iloc[0]
                    check(f'{tag} | {prep} | edge share | {arm} wide grid | {axis} {side}', float(np.mean(hit)), float(t.share))
                    check(f'{tag} | {prep} | picks on edge | {arm} wide grid | {axis} {side}', int(np.sum(hit)), int(t.picks_on_edge))
    for prep in PREPS:                                                      # rule L
        for fam in ('W-rbf', 'W-pool'):
            a, b = word[('s0_9', prep, fam)], word[('s10_19', prep, fam)]
            wd = a if (a == b and a in ('ahead', 'behind', 'level')) else 'not settled (no difference detected)' if {a, b} <= {'level', 'not settled'} else 'not settled (not replicated)'
            t = RD[(RD.rule == 'L') & (RD.prep == prep) & (RD.metric == 'f1') & (RD.item == fam)].iloc[0]
            check(f'rule L | {prep} | {fam} | word', wd, t.word, numeric=False)
    stored = [f[0] for g in ('band B', 'band C') for f in GROUPS[g]]          # rule P
    same = all(verdict[(tag, 'train_only', f)] == verdict[(tag, 'transductive', f)] for tag in SETS for f in stored)
    t = RD[(RD.rule == 'P') & (RD.metric == 'f1')].iloc[0]
    check('rule P | the twelve stored families have the same verdict under both preprocessing arms in both seed sets', 'unchanged' if same else 'changed', t.word, numeric=False)
    Cx = pd.DataFrame(checks)
    Cx.to_csv(os.path.join(HERE, 'recount_check.csv'), index=False)
    bad = Cx[~Cx.agree]
    print(f'recount: {len(Cx)} items compared with the tables of analyze.py, {len(bad)} disagree')
    if len(bad):
        print(bad.to_string())
        sys.exit(1)
    print('recount: all items agree')


if __name__ == '__main__':
    main()
