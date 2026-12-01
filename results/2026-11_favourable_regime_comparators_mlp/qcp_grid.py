#!/usr/bin/env python3
"""
qcp_grid.py -- results/2026-11_favourable_regime_comparators_mlp: the value ladders of the four graded
hyperparameters of the perceptron, the grid of each stage and the widening rule of RUNBOOK.md (section 3).
Standard library only, so the rule can be applied without the analysis environment.

  python3 qcp_grid.py init        stage 0 (the grid of the comparators run) and stage 1 (by the rule, from the
                                  stored picks of the comparators run) -> stage_grids.json
  python3 qcp_grid.py next K      picks of this run at stage K (parts/unit/*_k<K>.csv, all 200 units) -> the
                                  grid of stage K + 1, or the reason why a feature set stops -> stage_grids.json
  python3 qcp_grid.py show        the grids as values, with the number of fits

Reads aggregates only (one row per unit: the selected hyperparameters and CV accuracies).  No git.
"""
import csv
import glob
import itertools
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CMP = os.path.join(os.path.dirname(HERE), '2026-11_favourable_regime_comparators')
GRIDS = os.path.join(HERE, 'stage_grids.json')

# Ladders: every value a hyperparameter can take in this run, in order.  One ladder position of the network
# axis holds one network up to (256, 128) and two networks above it (a wider two-layer one and a deeper one).
NET_LADDER = [[(8,)], [(16,)], [(32,)], [(64,)], [(256,)], [(128, 64)], [(256, 128)],
              [(512, 256), (256, 128, 64)], [(768, 384), (384, 192, 96)], [(1024, 512), (512, 256, 128)]]
ALPHA_LADDER = [0.0, 1e-6, 1e-4, 1e-2, 1.0, 10.0, 100.0, 1000.0]
LR_LADDER = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
PAT_LADDER = [1, 2, 5, 10, 50, 100, 200, 400]
LADDERS = {'alpha': ALPHA_LADDER, 'net': NET_LADDER, 'lr': LR_LADDER, 'pat': PAT_LADDER}
AXES = ['alpha', 'net', 'lr', 'pat']          # order of scikit-learn GridSearchCV (sorted names): alpha slowest, patience fastest
AXIS_NAME = {'alpha': 'alpha (L2 penalty)', 'net': 'hidden layers', 'lr': 'initial learning rate', 'pat': 'patience of the early stopping (epochs)'}
STAGE0 = {'alpha': [1, 4], 'net': [3, 6], 'lr': [3, 5], 'pat': [3, 4]}     # first and last ladder position of the comparators grid
FS = ['pca', 'full']
POPULAR = 0.10                                 # share of the units above which a value counts as selected often
MAX_STAGE = 3
N_UNITS = 200
CAP0, CAP = 2000, 20000                        # epoch limit of the 96 points of the comparators grid, and of every other point
CMP_HP = {'alpha': 'alpha', 'net': 'hidden_layer_sizes', 'lr': 'learning_rate_init', 'pat': 'n_iter_no_change'}


def net_str(t):
    return '-'.join(str(int(x)) for x in t)


def net_tuple(s):
    if isinstance(s, (tuple, list)):
        return tuple(int(x) for x in s)
    s = str(s).strip().strip('()').replace(' ', '')
    return tuple(int(x) for x in s.replace(',', '-').split('-') if x)


def pos_of(axis, v):
    """Ladder position of a value."""
    L = LADDERS[axis]
    if axis == 'net':
        t = net_tuple(v)
        for i, rung in enumerate(L):
            if t in rung:
                return i
        raise ValueError(f'network {v} not on the ladder')
    if axis == 'pat':
        return L.index(int(float(v)))
    x = float(v)
    for i, u in enumerate(L):
        if (u == 0.0 and x == 0.0) or (u != 0.0 and abs(x / u - 1.0) < 1e-9):
            return i
    raise ValueError(f'{axis} = {v} not on the ladder')


def values(axis, lo, hi):
    L = LADDERS[axis]
    if axis == 'net':
        return [t for rung in L[lo:hi + 1] for t in rung]
    return list(L[lo:hi + 1])


def val_str(axis, v):
    return net_str(v) if axis == 'net' else (str(int(v)) if axis == 'pat' else repr(float(v)))


def pos_str(axis, p):
    return ' and '.join(val_str(axis, v) for v in values(axis, p, p))


def key(alpha, net, lr, pat):
    return f'{float(alpha)!r}|{net_str(net_tuple(net))}|{float(lr)!r}|{int(float(pat))}'


def points(lists):
    """The points of a stage grid in the order of GridSearchCV: (alpha, network, learning rate, patience)."""
    return list(itertools.product(*[values(a, *lists[a]) for a in AXES]))


def trajectories(lists):
    return list(itertools.product(*[values(a, *lists[a]) for a in AXES[:3]]))


def in_stage0(alpha, net, lr, pat):
    return all(STAGE0[a][0] <= pos_of(a, v) <= STAGE0[a][1] for a, v in zip(AXES, (alpha, net, lr, pat)))


def cap_of(alpha, net, lr, pat):
    return CAP0 if in_stage0(alpha, net, lr, pat) else CAP


def shares_of(picks):
    """picks: list of dicts axis -> value.  Returns axis -> {position: share of the units}."""
    out = {}
    for a in AXES:
        c = {}
        for p in picks:
            i = pos_of(a, p[a])
            c[i] = c.get(i, 0) + 1
        out[a] = {i: n / len(picks) for i, n in sorted(c.items())}
    return out


def next_lists(shares):
    """The widening rule: from one ladder step below the lowest value selected in more than 10 percent of the
    units to one step above the highest such value (clipped to the ladder)."""
    out = {}
    for a in AXES:
        pop = [i for i, s in shares[a].items() if s > POPULAR]
        if not pop:
            pop = [max(shares[a], key=lambda i: shares[a][i])]
        out[a] = [max(min(pop) - 1, 0), min(max(pop) + 1, len(LADDERS[a]) - 1)]
    return out


def edges(lists, shares):
    """Per axis and side: the share of the units whose pick is the end value of the stage grid, and whether
    it is above 10 percent.  alpha = 0 is the lower bound of the hyperparameter and never counts as a hit."""
    out = []
    for a in AXES:
        for side, p in (('lower', lists[a][0]), ('upper', lists[a][1])):
            s = shares[a].get(p, 0.0)
            bound = (a == 'alpha' and side == 'lower' and p == 0)
            ladder_end = (p == 0) if side == 'lower' else (p == len(LADDERS[a]) - 1)
            out.append({'axis': a, 'side': side, 'position': p, 'value': pos_str(a, p), 'share': s,
                        'hit': bool(s > POPULAR and not bound), 'bound_of_the_hyperparameter': bool(bound),
                        'end_of_the_ladder': bool(ladder_end)})
    return out


def describe(lists):
    if lists is None:
        return 'not run'
    n_t, n_p = len(trajectories(lists)), len(points(lists))
    return '; '.join(f"{AXIS_NAME[a]}: {', '.join(val_str(a, v) for v in values(a, *lists[a]))}" for a in AXES) + \
        f' [{n_p} points, {n_t} fits per fold]'


def load():
    with open(GRIDS) as f:
        return json.load(f)


def save(g):
    tmp = GRIDS + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(g, f, indent=1)
    os.replace(tmp, GRIDS)


def share_log(lists, shares):
    return {'grid': describe(lists), 'edges': edges(lists, shares),
            'pick_shares': {a: {pos_str(a, i): round(s, 4) for i, s in shares[a].items()} for a in AXES}}


def cmd_init():
    rows = list(csv.DictReader(open(os.path.join(CMP, 'per_seed.csv'))))
    assert len(rows) == N_UNITS
    g = {'note': 'ladder positions (first, last) per hyperparameter; null = the feature set is not run at that stage',
         'ladders': {a: [pos_str(a, i) for i in range(len(LADDERS[a]))] for a in AXES},
         'stages': {'0': {fs: dict(STAGE0) for fs in FS}, '1': {}}, 'log': {'0 (picks of the comparators run)': {}}}
    for fs in FS:
        picks = []
        for r in rows:
            d = dict(x.split('=', 1) for x in r[f'{fs}_mlp_rt_hp'].split(';'))
            picks.append({a: d[CMP_HP[a]] for a in AXES})
        sh = shares_of(picks)
        g['stages']['1'][fs] = next_lists(sh)
        g['log']['0 (picks of the comparators run)'][fs] = share_log(STAGE0, sh)
    save(g)
    cmd_show()


def cmd_next(k):
    g = load()
    files = sorted(glob.glob(os.path.join(HERE, 'parts', 'unit', f'*_k{k}.csv')))
    rows = [next(csv.DictReader(open(f))) for f in files]
    if len(rows) != N_UNITS:
        raise SystemExit(f'stage {k}: {len(rows)} of {N_UNITS} units present, the rule needs all of them')
    cur = g['stages'][str(k)]
    full_pick = sum(float(r['full_cv_acc']) > float(r['pca_cv_acc']) for r in rows) / len(rows)
    fs_share = {'pca': 1.0 - full_pick, 'full': full_pick}
    nxt, log = {}, {}
    seen = {fs: set() for fs in FS}
    for j in range(k + 1):
        for fs in FS:
            if g['stages'][str(j)].get(fs):
                seen[fs].update(key(*p) for p in points(g['stages'][str(j)][fs]))
    for fs in FS:
        sh = shares_of([{a: r[f'{fs}_{a}'] for a in AXES} for r in rows])
        last = max(j for j in range(k + 1) if g['stages'][str(j)].get(fs))
        lists_last = g['stages'][str(last)][fs]
        log[fs] = share_log(lists_last, sh)
        log[fs]['share_of_units_where_this_feature_set_is_the_perceptron_pick'] = round(fs_share[fs], 4)
        hit = [e for e in log[fs]['edges'] if e['hit']]
        if cur.get(fs) is None:
            nxt[fs], log[fs]['status'] = None, g['log'][str(last)][fs]['status'] if str(last) in g['log'] else 'not run'
            continue
        new = next_lists(sh)
        n_new = sum(key(*p) not in seen[fs] for p in points(new))
        if n_new == 0 and not hit:
            nxt[fs], log[fs]['status'] = None, 'finished: no end value of the grid is selected in more than 10 percent of the units'
        elif n_new == 0:
            nxt[fs], log[fs]['status'] = None, 'finished with an end value still selected in more than 10 percent of the units: the ladder ends there'
        elif k >= MAX_STAGE:
            nxt[fs], log[fs]['status'] = None, 'stopped at the stage limit with an end value still selected in more than 10 percent of the units'
        elif fs_share[fs] <= POPULAR:
            nxt[fs], log[fs]['status'] = None, ('stopped with an end value still selected in more than 10 percent of the units: this feature set is '
                                                 'the perceptron pick in at most 10 percent of the units')
        else:
            nxt[fs], log[fs]['status'] = new, f'continues: {n_new} new points'
    g['log'][str(k)] = log
    if any(v is not None for v in nxt.values()):
        g['stages'][str(k + 1)] = nxt
    save(g)
    cmd_show()


def cmd_show():
    g = load()
    for k in sorted(g['stages'], key=int):
        for fs in FS:
            print(f'stage {k} {fs}: {describe(g["stages"][k].get(fs))}')
    for k, lg in g['log'].items():
        for fs in FS:
            if fs in lg:
                e = '; '.join(f"{x['axis']} {x['side']} end {x['value']}: {x['share']:.3f}{' HIT' if x['hit'] else ''}" for x in lg[fs]['edges'])
                print(f'picks at stage {k} {fs}: {e}' + (f" | {lg[fs]['status']}" if 'status' in lg[fs] else ''))


if __name__ == '__main__':
    c = sys.argv[1] if len(sys.argv) > 1 else 'show'
    if c == 'init':
        cmd_init()
    elif c == 'next':
        cmd_next(int(sys.argv[2]))
    else:
        cmd_show()
