#!/usr/bin/env python
"""
mlx_recount.py -- results/2026-11_favourable_regime_comparators_mlp_ext: independent recount of the headline
numbers of this folder.

Written from scratch: it imports nothing from mlx_aggregate.py, mlx_grid.py, the stored qcp_*.py files or the
aggregation code of the earlier folders.  It starts from the per-unit stage parts of the stored perceptron folder
(one row per unit: the pick and its CV and test accuracy), counts where the picks sit, recomputes the lead with
its own sign-flip test (all 2^n sign patterns written out), applies the widening rule again to get the grid of
stage 4, and compares with the tables that mlx_aggregate.py wrote.

  python mlx_recount.py [--out .]        -> recount.csv, and "RECOUNT: all N numbers agree" or the list
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
PARTS = os.path.join(RES, '2026-11_favourable_regime_comparators_mlp', 'parts', 'unit')
CMP_PER_SEED = os.path.join(RES, '2026-11_favourable_regime_comparators', 'per_seed.csv')
ENC = ['medsiglip-448-v2', 'rad-dino']
SETS = [('s0-9', list(range(0, 10))), ('s10-19', list(range(10, 20))), ('s0-19', list(range(0, 20)))]
TEN = ['k5_pca_logreg', 'k5_rbf', 'stored_pca_rf', 'stored_pca_hgb', 'stored_pca_mlp', 'k5_full_logreg', 'k5_full_rbf', 'stored_full_rf', 'stored_full_hgb',
       'stored_full_mlp']
# the ladders, typed in again (stored ladder, then the three further steps of this folder)
NETS = ['8', '16', '32', '64', '256', '128-64', '256-128', '512-256|256-128-64', '768-384|384-192-96', '1024-512|512-256-128', '1280-640|640-320-160',
        '1536-768|768-384-192', '1792-896|896-448-224']
PATS = [1, 2, 5, 10, 50, 100, 200, 400, 800, 1600, 3200]
ALPHAS = [0.0, 1e-6, 1e-4, 1e-2, 1.0, 10.0, 100.0, 1000.0]
LRS = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
STAGE3 = {'alpha': (0, 5), 'net': (5, 9), 'lr': (2, 8), 'pat': (3, 7)}          # grid of stage 3 of the stored run, as ladder positions (its RUNBOOK, amendment 3)


def flip_p(d):
    d = np.asarray(d, dtype=np.float64)
    n = len(d)
    obs = abs(d.sum() / n)
    count = 0
    for start in range(0, 2 ** n, 2 ** 16):
        idx = np.arange(start, min(start + 2 ** 16, 2 ** n), dtype=np.int64)
        signs = 1.0 - 2.0 * ((idx[:, None] >> np.arange(n)[None, :]) & 1)
        count += int((np.abs(signs @ d) / n >= obs - 1e-12).sum())
    return count / float(2 ** n)


def near(x, ladder):
    for i, v in enumerate(ladder):
        if (v == 0 and x == 0) or (v != 0 and abs(x / v - 1.0) < 1e-9):
            return i
    raise ValueError(x)


def position(axis, v):
    if axis == 'net':
        s = str(v).strip()
        return [i for i, rung in enumerate(NETS) if s in rung.split('|')][0]
    if axis == 'pat':
        return PATS.index(int(float(v)))
    return near(float(v), ALPHAS if axis == 'alpha' else LRS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=HERE)
    a = ap.parse_args()
    rows = []
    for f in sorted(glob.glob(os.path.join(PARTS, '*_k3.csv'))):
        r = pd.read_csv(f, dtype={'pca_net': str, 'full_net': str}, float_precision='round_trip').iloc[0]
        rows.append({'model': r['model'], 'q': int(r['q']), 'seed': int(r['seed']), 'pca_cv_acc': float(r.pca_cv_acc), 'pca_acc': float(r.pca_acc),
                     'full_cv_acc': float(r.full_cv_acc), 'full_acc': float(r.full_acc),
                     **{f'pos_{ax}': position(ax, r[f'pca_{ax}']) for ax in ['alpha', 'net', 'lr', 'pat']}})
    u = pd.DataFrame(rows)
    assert len(u) == 200 and not u.duplicated(['model', 'q', 'seed']).any()
    st = pd.read_csv(CMP_PER_SEED, float_precision='round_trip')
    keep = ['model', 'q', 'seed', 'k5_q_acc', 'krr_rbf_cv_acc', 'krr_rbf_acc', 'pca_hgb_rt_cv_acc', 'pca_hgb_rt_acc', 'full_hgb_rt_cv_acc', 'full_hgb_rt_acc'] + \
           [c + s for c in TEN for s in ('_cv_acc', '_acc')]
    u = u.merge(st[keep], on=['model', 'q', 'seed'], validate='one_to_one')
    # perceptron: the feature set with the higher CV accuracy, the reduced features on a tie
    u['mlp_acc'] = np.where(u.full_cv_acc > u.pca_cv_acc, u.full_acc, u.pca_acc)
    # best classical model of the enlarged set with the perceptron of stage 3: first maximum of the CV accuracy, stored order
    order = [(c + '_cv_acc', c + '_acc') for c in TEN] + [('krr_rbf_cv_acc', 'krr_rbf_acc'), ('pca_cv_acc', 'pca_acc'), ('pca_hgb_rt_cv_acc', 'pca_hgb_rt_acc'),
                                                         ('full_cv_acc', 'full_acc'), ('full_hgb_rt_cv_acc', 'full_hgb_rt_acc')]
    best = []
    for _, r in u.iterrows():
        j = int(np.argmax(np.array([r[c] for c, _ in order], dtype=np.float64)))
        best.append(r[order[j][1]])
    u['best_acc'] = best

    out = []

    def check(name, mine, theirs, tol=1e-12):
        out.append({'quantity': name, 'recount': mine, 'aggregate': theirs, 'agree': int(abs(float(mine) - float(theirs)) <= tol)})

    lead = pd.read_csv(os.path.join(a.out, 'lead_widest_stage.csv'))
    for enc in ENC:
        for ss, seeds in SETS:
            g = u[(u.model == enc) & (u.seed.isin(seeds))]
            for col, comp in [('best_acc', 'best classical model with it'), ('mlp_acc', 'perceptron at the widest stage')]:
                d = (g.groupby('seed').k5_q_acc.mean() - g.groupby('seed')[col].mean()).to_numpy()
                t = lead[(lead.model == enc) & (lead.seedset == ss) & (lead.comparator == comp)].iloc[0]
                check(f'lead over the {comp}, {enc}, {ss}', float(d.mean()), t.delta_mean)
                check(f'adjusted p, {comp}, {enc}, {ss}', min(1.0, 12.0 * flip_p(d)), t.p_adjusted)
                check(f'seeds ahead, {comp}, {enc}, {ss}', int((d > 1e-12).sum()), t.wins)
    es = pd.read_csv(os.path.join(a.out, 'edge_shares.csv'))
    es = es[(es.feature_set == 'pca') & (es.scope == 'both encoders')]
    names = {'alpha': 'alpha (L2 penalty)', 'net': 'hidden layers', 'lr': 'initial learning rate', 'pat': 'patience of the early stopping (epochs)'}
    marked = {}
    for ax in ['alpha', 'net', 'lr', 'pat']:
        share = u[f'pos_{ax}'].value_counts() / len(u)
        marked[ax] = sorted(int(i) for i, s in share.items() if s > 0.10)
        for side, pos in [('lower', STAGE3[ax][0]), ('upper', STAGE3[ax][1])]:
            t = es[(es.hyperparameter == names[ax]) & (es.side == side)].iloc[0]
            check(f'edge share at stage 3, reduced features, {names[ax]}, {side} end', float(share.get(pos, 0.0)), t.share_of_units_with_the_pick_there)
    # the rule again: from one ladder step below the lowest value picked in more than 10 percent of the units to one step above the highest
    top = {'alpha': len(ALPHAS) - 1, 'net': len(NETS) - 1, 'lr': len(LRS) - 1, 'pat': len(PATS) - 1}
    grid4 = {ax: [max(min(marked[ax]) - 1, 0), min(max(marked[ax]) + 1, top[ax])] for ax in marked}
    n_net = sum(len(NETS[i].split('|')) for i in range(grid4['net'][0], grid4['net'][1] + 1))
    n_traj = (grid4['alpha'][1] - grid4['alpha'][0] + 1) * n_net * (grid4['lr'][1] - grid4['lr'][0] + 1)
    n_pts = n_traj * (grid4['pat'][1] - grid4['pat'][0] + 1)
    dec = json.load(open(os.path.join(a.out, 'decision.json')))
    lad = json.load(open(os.path.join(a.out, 'ladder.json')))
    for ax in marked:
        for j, side in enumerate(['first', 'last']):
            check(f'stage 4 grid by the rule, {names[ax]}, {side} ladder position', grid4[ax][j], lad['stage4_by_the_rule']['lists_stage4'][ax][j])
    check('stage 4 grid by the rule, points', n_pts, dec['stage4_points'])
    check('stage 4 grid by the rule, fits per fold', n_traj, dec['stage4_fits_per_fold'])
    check('units where the full embedding is the perceptron pick at stage 3', int((u.full_cv_acc > u.pca_cv_acc).sum()),
          round(200 * lad['stage4_by_the_rule']['share_of_units_where_the_full_embedding_is_the_perceptron_pick_at_stage3']))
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
