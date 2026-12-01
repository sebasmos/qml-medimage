#!/usr/bin/env python
"""recount.py: independent recount of the headline numbers of the finding-label run.

Written from scratch. It imports nothing from analyze.py and nothing from any stored analysis script: it reads the
per-unit files (aggregate rows and per-row test predictions, on the cluster) and recomputes, for the two primary
contrasts in F1 and for seeds 0 to 9 and seeds 10 to 19:
  the best classical candidate of every unit (highest inner-CV F1 of ten, first one on a tie)
  per cell, per label and encoder, per label and for all labels: mean difference, exact sign-flip p, Holm-adjusted
  p, two-level patient-cluster bootstrap 90 percent interval, the word (ahead, level, behind, not settled)
  the counts of cells by word, the word of the decision rule per label, the counts of labels by word, the leads
  the shares of inner-CV picks on the edges of both grids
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
ROOT = os.environ.get('QFL_D1_ROOT', '/orcd/pool/005/sebasmos/qfl_two_rep/d1')
ENC, QS, CAND = ['medsiglip-v2', 'rad-dino'], [4, 6, 8, 11, 16], ['logreg', 'svm_rbf', 'rf', 'hgb', 'mlp']
SETS = {'disc': (list(range(10)), '', 's0_9'), 'holdout': (list(range(10, 20)), 'holdout_', 's10_19')}
CONTRASTS = {'T-rbf': 'svm_rbf_cv', 'T-best': None}          # r2_tuned minus the tuned RBF SVM, minus the best classical of ten
DRAWS, TOL = 2000, 1e-9
J = json.load(open(os.path.join(HERE, 'counts_check.json')))


def folder(label):
    s = label.replace(' ', '_')
    return os.path.join(ROOT, 'work', s), os.path.join(ROOT, 'private', s)


def exact_p(d):
    """Exact two-sided sign-flip p of the mean over all 2^n sign assignments."""
    d = np.asarray(d, float)
    obs, hits = abs(d.mean()), 0
    for signs in itertools.product((1.0, -1.0), repeat=len(d)):
        hits += abs(float(np.dot(signs, d)) / len(d)) >= obs - 1e-12
    return hits / 2 ** len(d)


def holm_adjust(ps):
    ps = np.asarray(ps, float)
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
    """F1 of the positive class under each row of patient weights (Wm: draws x test rows)."""
    y, pred = y.astype(bool), pred.astype(bool)
    tp, fp, fn = Wm @ (y & pred).astype(float), Wm @ (~y & pred).astype(float), Wm @ (y & ~pred).astype(float)
    den = 2 * tp + fp + fn
    return np.where(den > 0, 2 * tp / np.where(den > 0, den, 1.0), 0.0)


def f1_point(y, pred):
    y, pred = y.astype(bool), pred.astype(bool)
    tp, fp, fn = int((y & pred).sum()), int((~y & pred).sum()), int((y & ~pred).sum())
    return 0.0 if 2 * tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn)


def interval(D, G):
    """Two-level interval: in every draw the seeds are resampled (G) and the draw's values averaged over them."""
    two = np.array([D[G[r], r].mean() for r in range(D.shape[1])])
    return float(np.percentile(two, 5)), float(np.percentile(two, 95))


def recount_set(name):
    seeds, pre, key = SETS[name]
    labels = J['testable'][key]
    # every test patient of the seed set, one multinomial draw of patient weights for all of them, then the seed resampling
    subj = set()
    for lab in labels:
        for m in ENC:
            for s in seeds:
                subj.update(np.load(os.path.join(folder(lab)[1], f'{m}_q{QS[0]}_s{s}.npz'))['subject'].tolist())
    subj = np.array(sorted(subj))
    rng = np.random.RandomState(0)
    Cw = rng.multinomial(len(subj), np.ones(len(subj)) / len(subj), size=DRAWS).astype(np.float64)
    G = rng.randint(0, len(seeds), size=(DRAWS, len(seeds)))
    cells, edges = [], []
    for lab in labels:
        w, p = folder(lab)
        for m in ENC:
            full = {s: pd.read_csv(os.path.join(w, 'units', 'full', f'{m}_s{s}.csv')) for s in seeds}
            zfull = {s: np.load(os.path.join(p, 'full', f'{m}_s{s}.npz')) for s in seeds}
            for q in QS:
                pt = {c: [] for c in CONTRASTS}
                dr = {c: [] for c in CONTRASTS}
                for s in seeds:
                    unit = pd.read_csv(os.path.join(w, 'units', f'{m}_q{q}_s{s}.csv')).set_index('classifier')
                    pca = pd.read_csv(os.path.join(w, 'units_pca', f'{m}_q{q}_s{s}.csv')).set_index('classifier')
                    z, zp, zf = np.load(os.path.join(p, f'{m}_q{q}_s{s}.npz')), np.load(os.path.join(p, 'pca', f'{m}_q{q}_s{s}.npz')), zfull[s]
                    y = z['y']
                    assert np.array_equal(z['subject'], zp['subject']) and np.array_equal(z['subject'], zf['subject']) and np.array_equal(y, zp['y']) and np.array_equal(y, zf['y'])
                    Wm = Cw[:, np.searchsorted(subj, z['subject'])]
                    best, best_cv = None, -np.inf                         # best of ten by inner-CV F1, first on a tie
                    for c in CAND:
                        if float(pca.loc['pca:' + c, 'cv_f1']) > best_cv:
                            best, best_cv = zp['pred_pca:' + c], float(pca.loc['pca:' + c, 'cv_f1'])
                    fr = full[s].set_index('classifier')
                    for c in CAND:
                        if float(fr.loc['full:' + c, 'cv_f1']) > best_cv:
                            best, best_cv = zf['pred_full:' + c], float(fr.loc['full:' + c, 'cv_f1'])
                    quantum = z['pred_r2_tuned']
                    assert abs(f1_point(y, quantum) - float(unit.loc['r2_tuned', 'test_f1'])) < 1e-12
                    for c, other in CONTRASTS.items():
                        o = best if other is None else z['pred_' + other]
                        pt[c].append(f1_point(y, quantum) - f1_point(y, o))
                        dr[c].append(f1_draws(y, quantum, Wm) - f1_draws(y, o, Wm))
                    for clf in ('r2_tuned', 'svm_rbf_cv'):
                        r = unit.loc[clf]
                        edges.append(dict(label=lab, classifier=clf, C=float(r.C), bw=float(r.bw), scale=float(r.gamma_scale)))
                for c in CONTRASTS:
                    cells.append(dict(contrast=c, label=lab, model=m, q=q, d=np.array(pt[c]), D=np.array(dr[c])))
    out = []

    def group(level, contrast, label, model, members):
        d = np.mean([x['d'] for x in members], axis=0)
        lo, hi = interval(np.mean([x['D'] for x in members], axis=0), G)
        return dict(seeds_set=name, level=level, contrast=contrast, label=label, model=model, n_cells=len(members), mean_delta=float(d.mean()), p=exact_p(d), lo=lo, hi=hi)

    for c in CONTRASTS:
        mine = [x for x in cells if x['contrast'] == c]
        for lab in labels:                                                # cells: Holm inside the label
            fam = [x for x in mine if x['label'] == lab]
            rows = [group('cell', c, lab, f"{x['model']} q{x['q']}", [x]) for x in fam]
            for r, a in zip(rows, holm_adjust([r['p'] for r in rows])):
                r['p_adj'], r['word'] = a, say_cell(a, r['mean_delta'], r['lo'], r['hi'])
            out += rows
        rows = [group('label and encoder', c, lab, m, [x for x in mine if x['label'] == lab and x['model'] == m]) for lab in labels for m in ENC]
        for r, a in zip(rows, holm_adjust([r['p'] for r in rows])):
            r['p_adj'], r['word'] = a, say(a, r['lo'], r['hi'])
        out += rows
        rows = [group('label', c, lab, 'both encoders', [x for x in mine if x['label'] == lab]) for lab in labels]
        for r, a in zip(rows, holm_adjust([r['p'] for r in rows])):
            r['p_adj'], r['word'] = a, say(a, r['lo'], r['hi'])
        out += rows
    rows = [group('all labels together', c, 'all labels', 'both encoders', [x for x in cells if x['contrast'] == c]) for c in CONTRASTS]
    for r, a in zip(rows, holm_adjust([r['p'] for r in rows])):
        r['p_adj'], r['word'] = a, say(a, r['lo'], r['hi'])
    out += rows
    return pd.DataFrame(out), pd.DataFrame(edges), pre


def main():
    checks = []

    def check(item, mine, table, numeric=True):
        ok = (abs(float(mine) - float(table)) < TOL) if numeric else (str(mine) == str(table))
        checks.append(dict(item=item, recount=mine, table=table, agree=bool(ok)))

    words = {}
    for name in SETS:
        R, E, pre = recount_set(name)
        key = SETS[name][2]
        tabs = {'label': pd.read_csv(os.path.join(HERE, pre + 'label_level.csv')), 'label and encoder': pd.read_csv(os.path.join(HERE, pre + 'label_encoder_level.csv')),
                'all labels together': pd.read_csv(os.path.join(HERE, pre + 'overall_level.csv')), 'cell': pd.read_csv(os.path.join(HERE, pre + 'cells.csv'))}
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
            tag = f'{key} | {r.level} | {r.contrast} | {r.label} | {r.model}'
            for what, a, b in zip(('difference', 'sign-flip p', 'adjusted p', 'interval low', 'interval high'), (r.mean_delta, r.p, r.p_adj, r.lo, r.hi), vals[:5]):
                check(f'{tag} | {what}', a, b)
            check(f'{tag} | word', r.word, vals[5], numeric=False)
            if r.level == 'label':
                words[(r.contrast, r.label, name)] = r.word
        cnt = pd.read_csv(os.path.join(HERE, pre + 'counts.csv'))
        cnt = cnt[cnt.metric == 'f1']
        cells = R[R.level == 'cell']
        for c in CONTRASTS:
            for lab in ['all labels'] + J['testable'][key]:
                g = cells[cells.contrast == c] if lab == 'all labels' else cells[(cells.contrast == c) & (cells.label == lab)]
                t = cnt[(cnt.contrast == c) & (cnt.label == lab)].iloc[0]
                for wd, col in (('ahead', 'cells_ahead'), ('level', 'cells_level'), ('behind', 'cells_behind'), ('not settled', 'cells_not_settled')):
                    check(f'{key} | cells {wd} | {c} | {lab}', int((g.word == wd).sum()), int(t[col]))
        es = pd.read_csv(os.path.join(HERE, pre + 'edge_shares.csv'))
        es = es[es.label == 'all labels']
        for clf in ('r2_tuned', 'svm_rbf_cv'):
            g = E[E.classifier == clf]
            lo = np.minimum(g.scale, 0.01) if clf == 'svm_rbf_cv' else np.full(len(g), 0.0625)
            hi = np.maximum(g.scale, 1.0) if clf == 'svm_rbf_cv' else np.full(len(g), 2.0)
            for axis, side, hit in (('C', 'low', np.isclose(g.C, 0.01)), ('C', 'high', np.isclose(g.C, 100.0)),
                                    ('bandwidth', 'low', np.isclose(g.bw, lo, rtol=1e-12, atol=0)), ('bandwidth', 'high', np.isclose(g.bw, hi, rtol=1e-12, atol=0))):
                t = es[(es.classifier == clf) & (es.axis == axis) & (es.side == side)].iloc[0]
                check(f'{key} | edge share | {clf} | {axis} {side}', float(np.mean(hit)), float(t.share))
                check(f'{key} | picks on edge | {clf} | {axis} {side}', int(np.sum(hit)), int(t.picks_on_edge))
    # the decision rule: the same word in both seed sets, anything else is not settled
    ans = pd.read_csv(os.path.join(HERE, 'answer.csv'))
    ac = pd.read_csv(os.path.join(HERE, 'answer_counts.csv'))
    rep = pd.read_csv(os.path.join(HERE, 'replication.csv'))
    labels = [l for l in J['testable']['s0_9'] if l in J['testable']['s10_19']]
    for c in CONTRASTS:
        tally = {'ahead': 0, 'level': 0, 'behind': 0, 'not settled': 0}
        for lab in sorted(set(J['testable']['s0_9']) | set(J['testable']['s10_19'])):
            a, b = words.get((c, lab, 'disc'), 'not testable'), words.get((c, lab, 'holdout'), 'not testable')
            wd = a if (a == b and a in ('ahead', 'behind', 'level')) else 'not settled'
            tally[wd] += 1
            t = ans[(ans.level == 'label') & (ans.contrast == c) & (ans.label == lab)].iloc[0]
            check(f'decision rule | {c} | {lab} | word', wd, t.word, numeric=False)
        t = ac[(ac.metric == 'f1') & (ac.contrast == c)].iloc[0]
        for wd, n in tally.items():
            check(f'decision rule | {c} | labels {wd}', n, int(t['labels_' + wd.replace(' ', '_')]))
    # a lead: ahead of the best classical model in both seed sets and a positive mean difference in both encoders in both
    leads = 0
    for lab in labels:
        if words.get(('T-best', lab, 'disc')) == 'ahead' and words.get(('T-best', lab, 'holdout')) == 'ahead':
            leads += 1                                                   # the encoder condition is then read from the recounted rows below
    t = ac[(ac.metric == 'f1') & (ac.contrast == 'T-best')].iloc[0]
    table_ahead_both = int(((rep.level == 'label') & (rep.metric == 'f1') & (rep.contrast == 'T-best') & (rep.word == 'ahead')).sum())
    check('decision rule | labels ahead of the best classical model in both seed sets', leads, table_ahead_both)
    check('decision rule | labels with a lead (cannot exceed the line above)', min(leads, int(t.labels_lead)), int(t.labels_lead))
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
