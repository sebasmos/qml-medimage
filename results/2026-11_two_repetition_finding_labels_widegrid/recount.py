#!/usr/bin/env python
"""recount.py: independent recount of the headline numbers of the wide-grid finding-label run.

Written from scratch. It imports nothing from analyze.py and nothing from any stored analysis script: it reads the
per-unit files (grid rows, per-row predictions of every grid point, classical candidates) and recomputes
  the staged edge rule of both arms from the inner-CV values (shares, two-value flatness, status, final grids)
  the inner-CV pick of both arms on the final grids, and the best classical candidate of ten of every unit
  in F1, for both preprocessing arms, seeds 0 to 9 and 10 to 19, the two primary contrasts at the cell, label and
  encoder, label and all-label levels: mean difference, exact sign-flip p, Holm-adjusted p, two-level patient-cluster
  bootstrap 90 percent interval, word; the counts of cells by word, the word of the decision rule per label, the counts
  of labels by word, the leads
and compares each with the tables written by analyze.py (recount_check.csv). Exit code 1 if anything disagrees.
Aggregates only are written and printed.
"""
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get('QFL_E2_ROOT', '/orcd/pool/005/sebasmos/qfl_two_rep/e2')
D1_ROOT = '/orcd/pool/005/sebasmos/qfl_two_rep/d1'
ENC, SHARED, QS = ['medsiglip-v2', 'rad-dino', 'vit-b32-timm'], ['medsiglip-v2', 'rad-dino'], [4, 6, 8, 11, 16]
PREPS, CAND = ['train_only', 'transductive'], ['logreg', 'svm_rbf', 'rf', 'hgb', 'mlp']
SETS = {'disc': (list(range(10)), '', 's0_9'), 'holdout': (list(range(10, 20)), 'holdout_', 's10_19')}
ROUNDS = ['r1', 'r2', 'r3', 'r4']
CONTRASTS = ['T-rbf', 'T-best']
DRAWS, TOL = 2000, 1e-9
J = json.load(open(os.path.join(HERE, 'counts_check.json')))
LABELS = [l for l in J['testable']['s0_9'] if l in J['testable']['s10_19']]
# grids and orders written out from the runbooks (section 3 here; the wide-grid runbook of the insurance run for the stored orders)
C0, C_REP = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0], [0.01, 0.1, 1.0, 10.0, 100.0]
B = [repr(x) for x in (1 / 128, 1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0, 2.0)]
START = {'quantum': (C0, B), 'rbf': (C0, ['scale', '1e-05', '0.0001', '0.001', '0.01', '0.1', '1'])}
MORE = {'quantum': {('C', 'high'): [1e5, 1e6, 1e7], ('C', 'low'): [1e-3, 1e-4, 1e-5], ('bw', 'low'): [repr(1 / 256), repr(1 / 512), repr(1 / 1024)], ('bw', 'high'): ['4.0', '8.0', '16.0']},
        'rbf': {('C', 'high'): [1e5, 1e6, 1e7], ('C', 'low'): [1e-3, 1e-4, 1e-5], ('bw', 'low'): ['1e-06', '1e-07', '1e-08'], ('bw', 'high'): ['10', '100', '1000']}}
Q_STORED = ([(C, b) for C in C_REP for b in ('0.25', '0.5', '1.0', '2.0')] + [(C, b) for C in C_REP for b in ('0.125', '0.0625')] +
            [(C, b) for C in (1000.0, 10000.0) for b in ('0.0625', '0.125', '0.25', '0.5', '1.0', '2.0')])
R_STORED = ([(C, g) for C in C_REP for g in ('scale', '0.01', '0.1', '1')] + [(C, g) for C in C_REP for g in ('0.001', '0.0001')] + [(C, '1e-05') for C in C_REP] +
            [(C, g) for C in (1000.0, 10000.0) for g in ('scale', '1e-05', '0.0001', '0.001', '0.01', '0.1', '1')])
assert len(Q_STORED) == len(set(Q_STORED)) == 42 and len(R_STORED) == len(set(R_STORED)) == 49
G1 = {'quantum': (C_REP, ['0.0625', '0.125', '0.25', '0.5', '1.0', '2.0']), 'rbf': (C_REP, ['scale', '0.01', '0.1', '1'])}


def slug(label):
    return label.replace(' ', '_')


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


def say(p_adj, lo, hi):
    if p_adj < 0.05 and lo > 0:
        return 'ahead'
    if p_adj < 0.05 and hi < 0:
        return 'behind'
    return 'level' if (lo > -0.01 and hi < 0.01) else 'not settled'


def say_cell(p_adj, delta, lo, hi):
    if p_adj < 0.05 and delta > 0:
        return 'ahead'
    if p_adj < 0.05 and delta < 0:
        return 'behind'
    return 'level' if (lo > -0.01 and hi < 0.01) else 'not settled'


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


def surface(lab, prep, m, q, s):
    """Per arm: list of (C, bandwidth label, bandwidth number, inner-CV F1, index in the per-row arrays, round)."""
    out = {'quantum': [], 'rbf': []}
    for rnd in ROUNDS:
        f = os.path.join(ROOT, 'work', rnd, slug(lab), 'grid', prep, f'{m}_q{q}_s{s}.csv')
        if not os.path.exists(f):
            continue
        d = pd.read_csv(f, dtype={'bw_label': str})
        for arm in out:
            for i, r in enumerate(d[d.arm == arm].itertuples()):
                out[arm].append((float(r.C), r.bw_label, float(r.bw), float(r.cv_f1), i, rnd))
    return out


def first_best(points, arm, cs, bws):
    """First maximum of the inner-CV F1 on the grid: the stored points in the stored order, then C ascending and, quantum,
    bandwidth descending; RBF, gamma ascending (`scale` first)."""
    stored = Q_STORED if arm == 'quantum' else R_STORED
    inside = {(p[0], p[1]): p for p in points if any(abs(p[0] - c) <= 1e-9 * c for c in cs) and p[1] in bws}
    assert len(inside) == len(cs) * len(bws), f'a grid point is missing: {arm} {len(inside)} of {len(cs) * len(bws)}'
    rest = [k for k in inside if k not in stored]
    rest.sort(key=(lambda k: (k[0], -float(k[1]))) if arm == 'quantum' else (lambda k: (k[0], -1.0 if k[1] == 'scale' else float(k[1]))))
    order = [k for k in stored if k in inside] + rest
    best = order[0]
    for k in order[1:]:
        if inside[k][3] > inside[best][3]:
            best = k
    return inside[best], inside


def staged_rule(S):
    """S: {(label, prep, encoder, q, seed): surface}. Returns the final grids per arm and the list of edge readings."""
    final, readings = {}, []
    for arm in ('quantum', 'rbf'):
        cs, bws = list(START[arm][0]), list(START[arm][1])
        used = {k: 0 for k in MORE[arm]}
        have_c = {p[0] for p in next(iter(S.values()))[arm]}
        have_b = {p[1] for p in next(iter(S.values()))[arm]}
        step = 0
        while True:
            stat = {}
            for prep in PREPS:
                for name, (seeds, _, key) in SETS.items():
                    units = [k for k in S if k[1] == prep and k[4] in seeds]
                    picks, per_c, per_b, lim = [], {}, {}, []
                    for k in units:
                        p, inside = first_best(S[k][arm], arm, cs, bws)
                        picks.append(p)
                        lim.append((min(v[2] for v in inside.values()), max(v[2] for v in inside.values())))
                        for c in cs:
                            per_c.setdefault(c, []).append(max(v[3] for kk, v in inside.items() if abs(kk[0] - c) <= 1e-9 * c))
                        for b in bws:
                            if b != 'scale':
                                per_b.setdefault(b, []).append(max(v[3] for kk, v in inside.items() if kk[1] == b))
                    sc, sb = sorted(cs), sorted([b for b in bws if b != 'scale'], key=float)
                    for axis, side, share, a, b in (
                            ('C', 'low', np.mean([abs(p[0] - sc[0]) <= 1e-9 * sc[0] for p in picks]), np.mean(per_c[sc[0]]), np.mean(per_c[sc[1]])),
                            ('C', 'high', np.mean([abs(p[0] - sc[-1]) <= 1e-9 * sc[-1] for p in picks]), np.mean(per_c[sc[-1]]), np.mean(per_c[sc[-2]])),
                            ('bw', 'low', np.mean([abs(p[2] - l[0]) <= 1e-12 * abs(l[0]) for p, l in zip(picks, lim)]), np.mean(per_b[sb[0]]), np.mean(per_b[sb[1]])),
                            ('bw', 'high', np.mean([abs(p[2] - l[1]) <= 1e-12 * abs(l[1]) for p, l in zip(picks, lim)]), np.mean(per_b[sb[-1]]), np.mean(per_b[sb[-2]]))):
                        status = 'closed (share)' if share <= 0.10 else 'closed (flat)' if abs(a - b) < 0.001 else 'open'
                        stat[(prep, key, axis, side)] = status
                        readings.append(dict(step=step, arm=arm, prep=prep, seeds_set=key, axis='C' if axis == 'C' else 'bandwidth', side=side, share=float(share),
                                             abs_difference=float(abs(a - b)), status=status))
            changed = False
            for (axis, side), vals in MORE[arm].items():
                if not any(v == 'open' for (p, k, a, s), v in stat.items() if a == axis and s == side):
                    continue
                if used[(axis, side)] >= 3:
                    continue
                v = vals[used[(axis, side)]]
                if (axis == 'C' and not any(abs(v - c) <= 1e-9 * c for c in have_c)) or (axis == 'bw' and v not in have_b):
                    continue
                if axis == 'C':
                    cs.append(v)
                else:
                    bws.append(v)
                used[(axis, side)] += 1
                changed = True
            if not changed:
                break
            step += 1
        final[arm] = (sorted(cs), bws)
    return final, readings


def main():
    checks = []

    def check(item, mine, table, numeric=True):
        ok = (abs(float(mine) - float(table)) < TOL) if numeric else (str(mine) == str(table))
        checks.append(dict(item=item, recount=mine, table=table, agree=bool(ok)))

    S = {(lab, prep, m, q, s): surface(lab, prep, m, q, s) for lab in LABELS for prep in PREPS for m in ENC for q in QS for s in range(20)}
    final, readings = staged_rule(S)
    GJ = json.load(open(os.path.join(HERE, 'grids.json')))
    ES = pd.read_csv(os.path.join(HERE, 'edge_stages.csv'))
    for arm in ('quantum', 'rbf'):
        check(f'edge rule | {arm} | final values of C', ' '.join(f'{c:g}' for c in final[arm][0]), ' '.join(f'{float(c):g}' for c in sorted(GJ[arm]['C'])), numeric=False)
        check(f'edge rule | {arm} | final bandwidths', ' '.join(sorted(final[arm][1])), ' '.join(sorted(GJ[arm]['bw'])), numeric=False)
    for r in readings:
        t = ES[(ES.step == r['step']) & (ES.arm == r['arm']) & (ES.prep == r['prep']) & (ES.seeds_set == r['seeds_set']) & (ES.axis == r['axis']) & (ES.side == r['side'])].iloc[0]
        lab = f"edge rule | step {r['step']} | {r['arm']} | {r['prep']} | {r['seeds_set']} | {r['axis']} {r['side']}"
        check(f'{lab} | share', r['share'], t.share)
        check(f'{lab} | difference of the two means', r['abs_difference'], t.abs_difference)
        check(f'{lab} | status', r['status'], t.status, numeric=False)
    words = {}
    for prep in PREPS:
        for name, (seeds, pre, key) in SETS.items():
            def arrays(lab, m, q, s):
                """Per-row arrays of one unit, per finished round, read into memory (no file is left open)."""
                out = {}
                for r in ROUNDS:
                    f = os.path.join(ROOT, 'private', r, slug(lab), prep, f'{m}_q{q}_s{s}.npz')
                    if os.path.exists(f):
                        with np.load(f) as zz:
                            out[r] = {k: zz[k] for k in zz.files}
                return out

            subj = set()
            for lab in LABELS:
                for m in ENC:
                    for s in seeds:
                        with np.load(os.path.join(ROOT, 'private', 'r1', slug(lab), prep, f'{m}_q{QS[0]}_s{s}.npz')) as zz:
                            subj.update(zz['subject'].tolist())
            subj = np.array(sorted(subj))
            rng = np.random.RandomState(0)
            Cw = rng.multinomial(len(subj), np.ones(len(subj)) / len(subj), size=DRAWS).astype(np.float64)
            G = rng.randint(0, len(seeds), size=(DRAWS, len(seeds)))
            cells = []
            for lab in LABELS:
                for m in ENC:
                    fdir = (os.path.join(ROOT, 'work', 'r1', slug(lab), 'units', 'full'), os.path.join(ROOT, 'private', 'r1', slug(lab), 'full')) if m not in SHARED else \
                           (os.path.join(D1_ROOT, 'work', slug(lab), 'units', 'full'), os.path.join(D1_ROOT, 'private', slug(lab), 'full'))
                    full = {}
                    for s in seeds:
                        with np.load(os.path.join(fdir[1], f'{m}_s{s}.npz')) as zz:
                            full[s] = (pd.read_csv(os.path.join(fdir[0], f'{m}_s{s}.csv')).set_index('classifier'), {k: zz[k] for k in zz.files})
                    for q in QS:
                        pt = {c: [] for c in CONTRASTS}
                        dr = {c: [] for c in CONTRASTS}
                        for s in seeds:
                            sf, z = S[(lab, prep, m, q, s)], arrays(lab, m, q, s)
                            y = z['r1']['y']
                            fr, fz = full[s]
                            assert np.array_equal(z['r1']['subject'], fz['subject']) and np.array_equal(y, fz['y'])
                            Wm = Cw[:, np.searchsorted(subj, z['r1']['subject'])]

                            def pred_of(arm, p):
                                return z[p[5]]['q_pred' if arm == 'quantum' else 'rbf_pred'][p[4]]

                            qp, _ = first_best(sf['quantum'], 'quantum', *final['quantum'])
                            rp, _ = first_best(sf['rbf'], 'rbf', *final['rbf'])
                            g1, _ = first_best(sf['rbf'], 'rbf', *G1['rbf'])
                            pca = pd.read_csv(os.path.join(ROOT, 'work', 'r1', slug(lab), 'pca', prep, f'{m}_q{q}_s{s}.csv')).set_index('classifier')
                            best, best_cv = None, -np.inf                # best of ten by inner-CV F1, PCA before full, stored order, first on a tie
                            for c in CAND:
                                cv, pr = (g1[3], pred_of('rbf', g1)) if c == 'svm_rbf' else (float(pca.loc['pca:' + c, 'cv_f1']), z['r1']['pred_pca:' + c])
                                if cv > best_cv:
                                    best, best_cv = pr, cv
                            for c in CAND:
                                if float(fr.loc['full:' + c, 'cv_f1']) > best_cv:
                                    best, best_cv = fz['pred_full:' + c], float(fr.loc['full:' + c, 'cv_f1'])
                            quantum = pred_of('quantum', qp)
                            for c, o in (('T-rbf', pred_of('rbf', rp)), ('T-best', best)):
                                pt[c].append(f1_point(y, quantum) - f1_point(y, o))
                                dr[c].append(f1_draws(y, quantum, Wm) - f1_draws(y, o, Wm))
                        for c in CONTRASTS:
                            cells.append(dict(contrast=c, label=lab, model=m, q=q, d=np.array(pt[c]), D=np.array(dr[c])))
            rows = []

            def group(level, contrast, label, model, members):
                d = np.mean([x['d'] for x in members], axis=0)
                lo, hi = interval(np.mean([x['D'] for x in members], axis=0), G)
                return dict(level=level, contrast=contrast, label=label, model=model, mean_delta=float(d.mean()), p=exact_p(d), lo=lo, hi=hi)

            for c in CONTRASTS:
                mine = [x for x in cells if x['contrast'] == c]
                for lab in LABELS:
                    rr = [group('cell', c, lab, f"{x['model']} q{x['q']}", [x]) for x in mine if x['label'] == lab]
                    for r, a in zip(rr, holm_adjust([r['p'] for r in rr])):
                        r['p_adj'], r['word'] = a, say_cell(a, r['mean_delta'], r['lo'], r['hi'])
                    rows += rr
                for level, rr in (('label and encoder', [group('label and encoder', c, lab, m, [x for x in mine if x['label'] == lab and x['model'] == m]) for lab in LABELS for m in ENC]),
                                  ('label', [group('label', c, lab, 'all', [x for x in mine if x['label'] == lab]) for lab in LABELS])):
                    for r, a in zip(rr, holm_adjust([r['p'] for r in rr])):
                        r['p_adj'], r['word'] = a, say(a, r['lo'], r['hi'])
                    rows += rr
            rr = [group('all labels together', c, 'all labels', 'all', [x for x in cells if x['contrast'] == c]) for c in CONTRASTS]
            for r, a in zip(rr, holm_adjust([r['p'] for r in rr])):
                r['p_adj'], r['word'] = a, say(a, r['lo'], r['hi'])
            rows += rr
            R = pd.DataFrame(rows)
            tabs = {'label': pd.read_csv(os.path.join(HERE, f'{prep}_{pre}label_level.csv')), 'label and encoder': pd.read_csv(os.path.join(HERE, f'{prep}_{pre}label_encoder_level.csv')),
                    'all labels together': pd.read_csv(os.path.join(HERE, f'{prep}_{pre}overall_level.csv')), 'cell': pd.read_csv(os.path.join(HERE, f'{prep}_{pre}cells.csv'))}
            for r in R.itertuples():
                t = tabs[r.level]
                t = t[(t.metric == 'f1') & (t.contrast == r.contrast)]
                if r.level == 'cell':
                    enc, q = r.model.split(' q')
                    t = t[(t.label == r.label) & (t.model == enc) & (t.q == int(q))].iloc[0]
                    vals = (t.delta_mean, t.p_signflip_two_sided, t.p_holm_family, t.two_lo90, t.two_hi90, t.verdict)
                else:
                    if r.level == 'label':
                        t = t[t.label == r.label]
                    elif r.level == 'label and encoder':
                        t = t[(t.label == r.label) & (t.model == r.model)]
                    t = t.iloc[0]
                    vals = (t.mean_delta, t.p_signflip_two_sided, t.p_holm, t.two_lo90, t.two_hi90, t.verdict)
                tag = f'{prep} | {key} | {r.level} | {r.contrast} | {r.label} | {r.model}'
                for what, a, b in zip(('difference', 'sign-flip p', 'adjusted p', 'interval low', 'interval high'), (r.mean_delta, r.p, r.p_adj, r.lo, r.hi), vals[:5]):
                    check(f'{tag} | {what}', a, b)
                check(f'{tag} | word', r.word, vals[5], numeric=False)
                if r.level == 'label':
                    words[(prep, r.contrast, r.label, name)] = r.word
            cnt = pd.read_csv(os.path.join(HERE, f'{prep}_{pre}counts.csv'))
            cnt = cnt[cnt.metric == 'f1']
            cl = R[R.level == 'cell']
            for c in CONTRASTS:
                for lab in ['all labels'] + LABELS:
                    g = cl[cl.contrast == c] if lab == 'all labels' else cl[(cl.contrast == c) & (cl.label == lab)]
                    t = cnt[(cnt.contrast == c) & (cnt.label == lab)].iloc[0]
                    for wd, col in (('ahead', 'cells_ahead'), ('level', 'cells_level'), ('behind', 'cells_behind'), ('not settled', 'cells_not_settled')):
                        check(f'{prep} | {key} | cells {wd} | {c} | {lab}', int((g.word == wd).sum()), int(t[col]))
    ans, ac = pd.read_csv(os.path.join(HERE, 'answer.csv')), pd.read_csv(os.path.join(HERE, 'answer_counts.csv'))
    for prep in PREPS:
        for c in CONTRASTS:
            tally = {'ahead': 0, 'level': 0, 'behind': 0, 'not settled': 0}
            for lab in LABELS:
                a, b = words[(prep, c, lab, 'disc')], words[(prep, c, lab, 'holdout')]
                wd = a if (a == b and a in ('ahead', 'behind', 'level')) else 'not settled'
                tally[wd] += 1
                t = ans[(ans.prep == prep) & (ans.level == 'label') & (ans.contrast == c) & (ans.label == lab)].iloc[0]
                check(f'decision rule | {prep} | {c} | {lab} | word', wd, t.word, numeric=False)
            t = ac[(ac.prep == prep) & (ac.metric == 'f1') & (ac.contrast == c)].iloc[0]
            for wd, n in tally.items():
                check(f'decision rule | {prep} | {c} | labels {wd}', n, int(t['labels_' + wd.replace(' ', '_')]))
            if c == 'T-best':
                check(f'decision rule | {prep} | leads cannot exceed the labels ahead of the best classical model in both seed sets', min(tally['ahead'], int(t.labels_lead)), int(t.labels_lead))
    Cx = pd.DataFrame(checks)
    Cx.to_csv(os.path.join(HERE, 'recount_check.csv'), index=False)
    bad = Cx[~Cx.agree]
    print(f'recount: {len(Cx)} items compared with the tables of analyze.py, {len(bad)} disagree')
    if len(bad):
        print(bad.head(60).to_string())
        sys.exit(1)
    print('recount: all items agree')


if __name__ == '__main__':
    main()
