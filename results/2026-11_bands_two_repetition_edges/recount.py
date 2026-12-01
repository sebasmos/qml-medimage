#!/usr/bin/env python
"""recount.py: independent recount of the headline numbers of the extended-grid run on the insurance cells.

Written from scratch. It imports nothing from analyze.py and nothing from any stored analysis script: it reads the
per-unit files of this run (grid rows and per-row predictions of every grid point), the per-row stores of the wide-grid
run (RBF arm and stored quantum picks) and the per-unit files of the classical candidates of
results/2026-11_bands_tuned_quantum, and recomputes, in F1, for both preprocessing arms, seeds 0 to 9 and 10 to 19, on
every reported grid:
  the inner-CV pick of every unit, the share of picks on each edge, the two-value flatness and the status of each edge
  the families W-rbf and W-pool with the Holm groups of the wide-grid run (their other families are recomputed for the
  adjustment): mean difference, exact sign-flip p, adjusted p, two-level patient-cluster bootstrap interval, word
  the word over the two seed sets and the outcome
and compares each with the tables written by analyze.py (recount_check.csv). Exit code 1 if anything disagrees.
Aggregates only are written and printed.
"""
import itertools
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get('QFL_E1_ROOT', '/orcd/pool/005/sebasmos/qfl_two_rep/e1')
D2_STORE = '/orcd/pool/005/sebasmos/qfl_two_rep/d2/private'
REP_UNITS, REP_STORE = '/orcd/pool/005/sebasmos/qtq_bands_tuned/units', '/orcd/pool/005/sebasmos/data_private/bands_tunedq'
ENC, QS, CAND = ['medsiglip-v2', 'rad-dino', 'vit-b32-timm'], [4, 6, 8, 11, 16], ['logreg', 'svm_rbf', 'rf', 'hgb', 'mlp']
PREPS = ['train_only', 'transductive']
SETS = {'s0_9': list(range(10)), 's10_19': list(range(10, 20))}
ROUNDS = ['r1', 'r2', 'r3', 'r4']
DRAWS, TOL = 2000, 1e-9
# candidate order of the stored 42-point grid, written out from the runbook of the wide-grid run: the 20 base points (C outer,
# beta 1/4 to 2 inner), the two lower betas, then the two larger C with beta ascending
C_REP, C_ADD = [0.01, 0.1, 1.0, 10.0, 100.0], [1000.0, 10000.0]
STORED = ([(C, b) for C in C_REP for b in (0.25, 0.5, 1.0, 2.0)] + [(C, b) for C in C_REP for b in (0.125, 0.0625)] +
          [(C, b) for C in C_ADD for b in (0.0625, 0.125, 0.25, 0.5, 1.0, 2.0)])
assert len(STORED) == 42 and len(set(STORED)) == 42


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


def word_of(p_adj, lo, hi):
    if p_adj < 0.05 and lo > 0:
        return 'ahead'
    if p_adj < 0.05 and hi < 0:
        return 'behind'
    return 'level' if (lo > -0.01 and hi < 0.01) else 'not settled'


def unit_points(prep, m, q, s):
    """Every fitted grid point of one unit and arm: {(C, beta): (inner-CV F1, test predictions)} over the finished rounds."""
    pts = {}
    for rnd in ROUNDS:
        g = os.path.join(ROOT, 'work', rnd, 'grid', prep, f'{m}_q{q}_s{s}.csv')
        if not os.path.exists(g):
            continue
        rows, z = pd.read_csv(g), np.load(os.path.join(ROOT, 'private', rnd, prep, f'{m}_q{q}_s{s}.npz'))
        for r in rows.itertuples():
            i = int(np.flatnonzero(np.isclose(z['C'], r.C, rtol=1e-9) & np.isclose(z['bw'], r.bw, rtol=1e-12))[0])
            pts[(float(r.C), float(r.bw))] = (float(r.cv_f1), z['pred'][i])
    return pts


def choose(pts, bw_from, c_to):
    """First maximum of the inner-CV F1 on the grid: stored points in the stored order, then the others, C ascending and beta descending."""
    inside = [p for p in pts if p[1] >= bw_from - 1e-12 and p[0] <= c_to * (1 + 1e-9)]
    order = [p for p in STORED if p in inside] + sorted([p for p in inside if p not in STORED], key=lambda p: (p[0], -p[1]))
    best = order[0]
    for p in order[1:]:
        if pts[p][0] > pts[best][0]:
            best = p
    return best, inside


def main():
    checks = []

    def check(item, mine, table, numeric=True):
        ok = (abs(float(mine) - float(table)) < TOL) if numeric else (str(mine) == str(table))
        checks.append(dict(item=item, recount=mine, table=table, agree=bool(ok)))

    FL, ES, RD = pd.read_csv(os.path.join(HERE, 'family_level.csv')), pd.read_csv(os.path.join(HERE, 'edge_stages.csv')), pd.read_csv(os.path.join(HERE, 'reading.csv'))
    grids = ES[['grid', 'k', 'j']].drop_duplicates()
    words = {}
    for prep in PREPS:
        allpts = {(m, q, s): unit_points(prep, m, q, s) for m in ENC for q in QS for s in range(20)}
        for tag, seeds in SETS.items():
            subj = set()
            for m in ENC:
                for s in seeds:
                    subj.update(np.load(os.path.join(D2_STORE, prep, f'{m}_q{QS[0]}_s{s}.npz'))['subject'].tolist())
            subj = np.array(sorted(subj))
            rng = np.random.RandomState(0)
            Cw = rng.multinomial(len(subj), np.ones(len(subj)) / len(subj), size=DRAWS).astype(np.float64)
            G = rng.randint(0, len(seeds), size=(DRAWS, len(seeds)))
            stored, y_of, W_of = {}, {}, {}
            for m in ENC:
                for s in seeds:
                    fz = np.load(os.path.join(REP_STORE, 'full', f'{m}_s{s}.npz'))
                    fr = pd.read_csv(os.path.join(REP_UNITS, 'full', f'{m}_s{s}.csv')).set_index('classifier')
                    for q in QS:
                        z = np.load(os.path.join(D2_STORE, prep, f'{m}_q{q}_s{s}.npz'))
                        pz = np.load(os.path.join(REP_STORE, prep, f'{m}_q{q}_s{s}.npz'))
                        pr = pd.read_csv(os.path.join(REP_UNITS, prep, f'{m}_q{q}_s{s}.csv')).set_index('classifier')
                        y = z['y']
                        assert np.array_equal(z['subject'], pz['subject']) and np.array_equal(z['subject'], fz['subject']) and np.array_equal(y, pz['y']) and np.array_equal(y, fz['y'])
                        cands = [(float(pr.loc['pca:' + c, 'cv_f1']), pz['pred_pca:' + c]) for c in CAND] + [(float(fr.loc['full:' + c, 'cv_f1']), fz['pred_full:' + c]) for c in CAND]
                        best = cands[0]
                        for c in cands[1:]:
                            if c[0] > best[0]:
                                best = c
                        y_of[(m, q, s)] = y
                        W_of[(m, q, s)] = Cw[:, np.searchsorted(subj, z['subject'])]
                        stored[(m, q, s)] = {'rbf_wide': z['pred_rbf_wide'], 'rbf_rep': z['pred_rbf_rep'], 'q_rep': z['pred_q_rep'], 'qsvm_bal': z['pred_qsvm_bal'],
                                             'qsvm_bal_b0.25': z['pred_qsvm_bal_b0.25'], 'ten': best[1]}
            for g in grids.itertuples():
                bw_from, c_to = 2.0 ** -(4 + g.k), 10.0 ** (4 + g.j)
                pick, pick_pred = {}, {}
                for key in y_of:
                    p, inside = choose(allpts[key], bw_from, c_to)
                    pick[key], pick_pred[key] = p, allpts[key][p][1]
                # edges: shares and the two-value flatness
                cs, bs = sorted({p[0] for p in inside}), sorted({p[1] for p in inside})
                for axis, side, vals, pos in (('C', 'low', cs, 0), ('C', 'high', cs[::-1], 0), ('bandwidth', 'low', bs, 1), ('bandwidth', 'high', bs[::-1], 1)):
                    share = float(np.mean([abs(pick[k][pos] - vals[0]) <= 1e-9 * abs(vals[0]) for k in pick]))
                    means = []
                    for v in vals[:2]:
                        means.append(np.mean([max(c for (pt, (c, _)) in allpts[k].items() if abs(pt[pos] - v) <= 1e-9 * abs(v) and pt[1] >= bw_from - 1e-12 and pt[0] <= c_to * (1 + 1e-9))
                                              for k in pick]))
                    status = 'closed (share)' if share <= 0.10 else 'closed (flat)' if abs(means[0] - means[1]) < 0.001 else 'open'
                    t = ES[(ES.grid == g.grid) & (ES.seeds_set == tag) & (ES.prep == prep) & (ES.axis == axis) & (ES.side == side)].iloc[0]
                    lab = f'{g.grid} | {tag} | {prep} | edge {axis} {side}'
                    check(f'{lab} | share', share, t.share)
                    check(f'{lab} | difference of the two means', abs(means[0] - means[1]), t.abs_difference)
                    check(f'{lab} | status', status, t.status, numeric=False)
                # families of the two Holm groups
                def fam(a, b):
                    d, D = [], []
                    for m in ENC:
                        for q in QS:
                            pt, dr = [], []
                            for s in seeds:
                                k = (m, q, s)
                                pa = pick_pred[k] if a == 'pick' else stored[k][a]
                                pb = pick_pred[k] if b == 'pick' else stored[k][b]
                                pt.append(f1_point(y_of[k], pa) - f1_point(y_of[k], pb))
                                dr.append(f1_draws(y_of[k], pa, W_of[k]) - f1_draws(y_of[k], pb, W_of[k]))
                            d.append(np.array(pt)); D.append(np.array(dr))
                    d, D = np.mean(d, axis=0), np.mean(D, axis=0)
                    lo, hi = interval(D, G)
                    return dict(mean_delta=float(d.mean()), p=exact_p(d), lo=lo, hi=hi)
                head = {'W-rbf': fam('pick', 'rbf_wide'), 'DW-q': fam('pick', 'q_rep'), 'DW-rbf': fam('rbf_wide', 'rbf_rep')}
                sec = {'R-rbf': fam('q_rep', 'rbf_rep'), 'Wq-rep': fam('pick', 'rbf_rep'), 'U-rbfw': fam('qsvm_bal', 'rbf_wide'), 'U025-rbfw': fam('qsvm_bal_b0.25', 'rbf_wide'),
                       'W-pool': fam('pick', 'ten')}
                for grp in (head, sec):
                    for (name, r), a_p in zip(grp.items(), holm_adjust([r['p'] for r in grp.values()])):
                        r['p_adj'], r['word'] = a_p, word_of(a_p, r['lo'], r['hi'])
                for name, r in (('W-rbf', head['W-rbf']), ('W-pool', sec['W-pool'])):
                    t = FL[(FL.grid == g.grid) & (FL.seeds_set == tag) & (FL.prep == prep) & (FL.metric == 'f1') & (FL.family == name)].iloc[0]
                    lab = f'{g.grid} | {tag} | {prep} | {name}'
                    for what, a, b in (('difference', r['mean_delta'], t.mean_delta), ('sign-flip p', r['p'], t.p_signflip_two_sided), ('adjusted p', r['p_adj'], t.p_holm),
                                       ('interval low', r['lo'], t.two_lo90), ('interval high', r['hi'], t.two_hi90)):
                        check(f'{lab} | {what}', a, b)
                    check(f'{lab} | word', r['word'], t.word, numeric=False)
                    words[(g.grid, prep, name, tag)] = r['word']
    for g in grids.itertuples():
        for prep in PREPS:
            w = {}
            for name in ('W-rbf', 'W-pool'):
                a, b = words[(g.grid, prep, name, 's0_9')], words[(g.grid, prep, name, 's10_19')]
                w[name] = a if (a == b and a in ('ahead', 'behind', 'level')) else 'not settled (no difference detected)' if {a, b} <= {'level', 'not settled'} else 'not settled (not replicated)'
                t = RD[(RD.grid == g.grid) & (RD.prep == prep) & (RD.metric == 'f1') & (RD.family == name)].iloc[0]
                check(f'{g.grid} | {prep} | {name} | word over both seed sets', w[name], t.word, numeric=False)
            t = RD[(RD.grid == g.grid) & (RD.prep == prep) & (RD.metric == 'f1') & (RD.family == 'outcome')].iloc[0]
            check(f'{g.grid} | {prep} | outcome is "unchanged"', bool(w['W-rbf'] == 'level' and w['W-pool'] == 'behind'), bool(t.word == 'unchanged'), numeric=False)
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
