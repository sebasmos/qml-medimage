#!/usr/bin/env python
"""analyze.py: the edge rule and the statistics of the wide-grid finding-label run (RUNBOOK sections 1 to 8).
Aggregates only are written and printed. Per-row predictions are read from the private stores on the cluster.

  python analyze.py edges      the edge rule on both arms, from inner-CV values only, both seed sets (edge_stages.csv,
                               plateau.csv, stopped_summary.csv, grids.json); says whether the rule asks for a further round
  python analyze.py disc       seeds 0 to 9, both preprocessing arms: all tables (prefix <arm>_)
  python analyze.py freeze     checksums of the tables of seeds 0 to 9 -> freeze.json (commit and push before the rest)
  python analyze.py holdout    seeds 10 to 19 (prefix <arm>_holdout_); needs freeze.json
  python analyze.py pooled20   the 20 seeds pooled, secondary (prefix <arm>_pooled20_); needs freeze.json
  python analyze.py compare    both seed sets against the decision rule (replication.csv, answer.csv, answer_counts.csv)

Files of seeds 10 to 19 are opened by `edges` for their inner-CV columns only, and by holdout and pooled20. The
statistics are those of results/2026-11_two_repetition_finding_labels/analyze.py (its functions best_candidates, Boot
and tables, imported and called): this file reads the picks off the stored grid surfaces, writes them in the layout that
those functions read (a folder on the node) and passes the contrasts of RUNBOOK section 4.
"""
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.dirname(HERE)
ROOT = os.environ.get('QFL_E2_ROOT', '/orcd/pool/005/sebasmos/qfl_two_rep/e2')
WORK, STORE = os.path.join(ROOT, 'work'), os.path.join(ROOT, 'private')
OUT = os.environ.get('QFL_E2_OUT', HERE)
PARTIAL = os.environ.get('QFL_E2_PARTIAL', '')          # test of the code only: 'labels;encoders;qs;seeds A;seeds B' (| between labels)
TEST_REPRO = bool(os.environ.get('QFL_E2_TEST_REPRO'))  # test of the code only: also run the comparisons with the first run on the partial units
D1_DIR = os.path.join(RESULTS, '2026-11_two_repetition_finding_labels')
D1_ROOT = os.environ.get('QFL_E2_D1ROOT', '/orcd/pool/005/sebasmos/qfl_two_rep/d1')
DERIVED = os.path.join(os.environ.get('QFL_TMP', '/tmp'), f'qfl_e2_derived_{os.getpid()}')

LABELS = ['Atelectasis', 'Cardiomegaly', 'Lung Opacity', 'No Finding', 'Pleural Effusion', 'Support Devices']
ENCODERS = ['medsiglip-v2', 'rad-dino', 'vit-b32-timm']
SHARED = ['medsiglip-v2', 'rad-dino']
QS = [4, 6, 8, 11, 16]
PREPS = ['train_only', 'transductive']
SEEDS = {'disc': list(range(10)), 'holdout': list(range(10, 20)), 'pooled20': list(range(20))}
if PARTIAL:
    _l, _e, _q, _a, _b = PARTIAL.split(';')
    LABELS, ENCODERS, QS = _l.split('|'), _e.split(','), [int(x) for x in _q.split(',')]
    SHARED = [m for m in SHARED if m in ENCODERS]
    _a, _b = [int(x) for x in _a.split(',')], [int(x) for x in _b.split(',')]
    SEEDS = {'disc': _a, 'holdout': _b, 'pooled20': sorted(set(_a + _b))}
PREFIX = {'disc': '', 'holdout': 'holdout_', 'pooled20': 'pooled20_'}
SET_KEY = {'disc': 's0_9', 'holdout': 's10_19'}
ROUNDS = ['r1', 'r2', 'r3', 'r4']
EDGE_MAX, FLAT, MAX_STAGES = 0.10, 0.001, 3
CONTRASTS = [('T-rbf', 'r2_tuned', 'svm_rbf_cv', 'primary'), ('T-best', 'r2_tuned', 'best:pool', 'primary'),
             ('C1-rbf', 'r2_C1', 'svm_rbf_cv', 'secondary'), ('C1-best', 'r2_C1', 'best:pool', 'secondary'),
             ('T-best-pca', 'r2_tuned', 'best:pca', 'secondary'), ('T-best-full', 'r2_tuned', 'best:full', 'secondary'),
             ('DG-q', 'r2_tuned', 'r2_g1', 'secondary'), ('DG-rbf', 'svm_rbf_cv', 'rbf_g1', 'secondary'),
             ('G1-rbf', 'r2_g1', 'rbf_g1', 'reference'), ('G1-best', 'r2_g1', 'best:pool', 'reference')]
PRIMARY = ['T-rbf', 'T-best']
COMPARATOR = {'T-rbf': 'tuned RBF SVM, same PCA features', 'T-best': 'best classical model (ten tuned candidates)'}
MINE = ['r2_tuned', 'svm_rbf_cv', 'r2_C1', 'svm_rbf_bal', 'r2_g1', 'rbf_g1']
BC = ['logreg', 'svm_rbf', 'rf', 'hgb', 'mlp']
# starting grids and the lists of further values (RUNBOOK section 3); bandwidths are named by their label in the grid rows
C0 = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]
START = {'quantum': {'C': C0, 'bw': [repr(b) for b in (1 / 128, 1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0, 2.0)]},
         'rbf': {'C': C0, 'bw': ['scale', '1e-05', '0.0001', '0.001', '0.01', '0.1', '1']}}
NEXT = {'quantum': {('C', 'high'): [1e5, 1e6, 1e7], ('C', 'low'): [1e-3, 1e-4, 1e-5], ('bw', 'low'): [repr(1 / 256), repr(1 / 512), repr(1 / 1024)], ('bw', 'high'): ['4.0', '8.0', '16.0']},
        'rbf': {('C', 'high'): [1e5, 1e6, 1e7], ('C', 'low'): [1e-3, 1e-4, 1e-5], ('bw', 'low'): ['1e-06', '1e-07', '1e-08'], ('bw', 'high'): ['10', '100', '1000']}}
G1 = {'quantum': {'C': C0[:5], 'bw': [repr(b) for b in (1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0, 2.0)]}, 'rbf': {'C': C0[:5], 'bw': ['scale', '0.01', '0.1', '1']}}
# CPU families by CPU model, as surveyed in results/2026-11_scale_v3_cpu_check (its RUNBOOK, survey of the node types): a unit
# is reproduced bit for bit on a node of the same family and not on another (single-precision PCA).
FAMILY = [('haswell (AVX2)', ('EPYC 7452', 'EPYC 7513', 'EPYC 7542', 'EPYC 7543', 'EPYC 7643', 'EPYC 7763')),
          ('cooperlake (AVX-512 with BF16)', ('EPYC 9474F', 'EPYC 9575F', 'EPYC 9654', '6448Y', '8462Y', '8562Y', '8568Y', '8580', '6767P'))]


def cpu_family(cpu):
    c = str(cpu).upper()
    for name, keys in FAMILY:
        if any(k.upper() in c for k in keys):
            return name
    return 'not surveyed'

FREEZE_SUFFIX = ['all_results.csv', 'cells.csv', 'label_encoder_level.csv', 'label_level.csv', 'label_level_shared.csv', 'overall_level.csv', 'q_level.csv', 'counts.csv',
                 'tuning_summary.csv', 'fold_check.csv']


def load_script(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


D1A = load_script('d1_analyze', os.path.join(D1_DIR, 'analyze.py'))          # statistics of the first finding-label run
D1A.CONTRASTS, D1A.PRIMARY, D1A.ROLE = CONTRASTS, PRIMARY, {c: r for c, _, _, r in CONTRASTS}
md, holm = D1A.md, D1A.holm
W = load_script('qe6_run', os.path.join(RESULTS, '2026-11_bands_tuned_quantum_widegrid', 'run.py'))    # candidate orders of the stored wide grids
Q_ORDER = [(float(C), repr(float(b))) for C, b in W.Q_WIDE]
R_ORDER = [(float(C), str(g)) for C, g in W.R_WIDE]
assert len(Q_ORDER) == 42 and len(R_ORDER) == 49 and set(b for _, b in R_ORDER) == set(START['rbf']['bw'])
STORED_ORDER = {'quantum': {p: i for i, p in enumerate(Q_ORDER)}, 'rbf': {p: i for i, p in enumerate(R_ORDER)}}


def out(name):
    return os.path.join(OUT, name)


def slug(label):
    return label.replace(' ', '_')


def md5(path):
    return hashlib.md5(open(path, 'rb').read()).hexdigest()


def testable(arm):
    if PARTIAL:
        return LABELS
    J = json.load(open(os.path.join(HERE, 'counts_check.json')))
    assert J['verification_passed'], 'the joins were not verified'
    sets = ['s0_9', 's10_19'] if arm in ('pooled20', 'all') else [SET_KEY[arm]]
    return [l for l in LABELS if all(l in J['testable'][s] for s in sets)]


# ----------------------------------------------------------------------------- grid surfaces
def rank_key(arm, C, lab):
    """Candidate order (ties go to the first): the points of the stored wide grid in its order, then the other points
    with C ascending and, quantum, bandwidth descending; RBF, gamma ascending."""
    i = STORED_ORDER[arm].get((C, lab))
    if i is not None:
        return (0, i, 0.0)
    return (1, C, -float(lab)) if arm == 'quantum' else (1, C, -1.0 if lab == 'scale' else float(lab))


def unit_surface(label, prep, m, q, s, cols=None):
    """All grid rows of one unit and arm over the finished rounds, in the candidate order of each arm."""
    fs = [os.path.join(WORK, r, slug(label), 'grid', prep, f'{m}_q{q}_s{s}.csv') for r in ROUNDS]
    fs = [(r, f) for r, f in zip(ROUNDS, fs) if os.path.exists(f)]
    assert fs and fs[0][0] == 'r1', f'unit not found: {label} {prep} {m} q{q} seed {s}'
    d = pd.concat([pd.read_csv(f, usecols=cols, dtype={'bw_label': str}).assign(round=r) for r, f in fs], ignore_index=True)
    d['bw_label'] = d.bw_label.astype(str)
    d['C'] = d.C.astype(float)
    d['rk'] = [rank_key(a, C, b) for a, C, b in zip(d.arm, d.C, d.bw_label)]
    return d.sort_values(['arm', 'rk'], kind='stable').reset_index(drop=True)


def pick(d, arm, grid):
    """Row of the first maximum of the inner-CV F1 among the points of `grid` ({'C': [...], 'bw': [labels]}) of one arm."""
    g = d[(d.arm == arm) & d.C.isin(grid['C']) & d.bw_label.isin(grid['bw'])]
    assert len(g) == len(grid['C']) * len(grid['bw']), f'a point of the grid is missing ({arm}: {len(g)} of {len(grid["C"]) * len(grid["bw"])})'
    return g.loc[g.cv_f1.idxmax()]


INNER_COLS = ['label', 'prep', 'model', 'q', 'seed', 'arm', 'C', 'bw', 'bw_label', 'cv_f1', 'folds_stopped', 'full_stopped', 'folds_capped', 'full_capped', 'limit_sec', 'host', 'cpu', 'cv_max_sec', 'full_sec']


def load_inner(labels):
    """Inner-CV columns of every unit and arm, both seed sets (no test column is read)."""
    rows = []
    for lab in labels:
        for prep in PREPS:
            for m in ENCODERS:
                for q in QS:
                    for s in SEEDS['pooled20']:
                        rows.append(unit_surface(lab, prep, m, q, s, cols=INNER_COLS))
    G = pd.concat(rows, ignore_index=True)
    G['seeds_set'] = np.where(G.seed.isin(SEEDS['disc']), 's0_9', 's10_19')
    G['unit'] = G.label + '|' + G.prep + '|' + G.model + '|' + G.q.astype(str) + '|' + G.seed.astype(str)
    return G


def read_edges(G, arm, grid):
    """Shares and flatness of the four edges of one arm on one grid, per preprocessing arm and seed set."""
    g = G[(G.arm == arm) & G.C.isin(grid['C']) & G.bw_label.isin(grid['bw'])]
    n_units = g.unit.nunique()
    assert len(g) == n_units * len(grid['C']) * len(grid['bw']), f'{arm}: a point of the grid is missing in some unit'
    pk = g.loc[g.groupby('unit', sort=False).cv_f1.idxmax()]                 # rows are in candidate order: the first maximum
    lim = g.groupby('unit', sort=False).bw.agg(['min', 'max'])
    pk = pk.assign(bw_min=lim['min'].loc[pk.unit].to_numpy(), bw_max=lim['max'].loc[pk.unit].to_numpy())
    cs = sorted(grid['C'])
    fixed = sorted([b for b in grid['bw'] if b != 'scale'], key=float)       # for the flatness of a bandwidth edge `scale` is left out
    rows = []
    for (prep, ss), p in pk.groupby(['prep', 'seeds_set'], sort=False):
        gg = g[(g.prep == prep) & (g.seeds_set == ss)]
        mC = gg.groupby(['unit', 'C']).cv_f1.max().groupby('C').mean()
        mB = gg[gg.bw_label != 'scale'].groupby(['unit', 'bw_label']).cv_f1.max().groupby('bw_label').mean()
        for axis, side, hit, a, b, ev, nv in (
                ('C', 'low', np.isclose(p.C, cs[0], rtol=1e-9), mC.loc[cs[0]], mC.loc[cs[1]], cs[0], cs[1]),
                ('C', 'high', np.isclose(p.C, cs[-1], rtol=1e-9), mC.loc[cs[-1]], mC.loc[cs[-2]], cs[-1], cs[-2]),
                ('bw', 'low', np.isclose(p.bw, p.bw_min, rtol=1e-12, atol=0), mB.loc[fixed[0]], mB.loc[fixed[1]], fixed[0], fixed[1]),
                ('bw', 'high', np.isclose(p.bw, p.bw_max, rtol=1e-12, atol=0), mB.loc[fixed[-1]], mB.loc[fixed[-2]], fixed[-1], fixed[-2])):
            share, flat = float(np.mean(hit)), bool(abs(float(a) - float(b)) < FLAT)
            rows.append(dict(arm=arm, prep=prep, seeds_set=ss, axis='C' if axis == 'C' else 'bandwidth', side=side, edge_value=str(ev), next_value=str(nv), units=len(p),
                             picks_on_edge=int(np.sum(hit)), share=share, mean_best_cv_f1_edge=float(a), mean_best_cv_f1_next=float(b), abs_difference=abs(float(a) - float(b)),
                             within_0_10=bool(share <= EDGE_MAX), flat=flat, status='closed (share)' if share <= EDGE_MAX else 'closed (flat)' if flat else 'open'))
    plat = [dict(arm=arm, prep=prep, seeds_set=ss, axis='C', value=str(v), mean_best_cv_f1=float(x)) for (prep, ss), gg in g.groupby(['prep', 'seeds_set'], sort=False)
            for v, x in gg.groupby(['unit', 'C']).cv_f1.max().groupby('C').mean().items()]
    plat += [dict(arm=arm, prep=prep, seeds_set=ss, axis='bandwidth', value=str(v), mean_best_cv_f1=float(x)) for (prep, ss), gg in g.groupby(['prep', 'seeds_set'], sort=False)
             for v, x in gg.groupby(['unit', 'bw_label']).cv_f1.max().groupby('bw_label').mean().items()]
    per_label = pk.assign(C_low=np.isclose(pk.C, cs[0], rtol=1e-9), C_high=np.isclose(pk.C, cs[-1], rtol=1e-9), bw_low=np.isclose(pk.bw, pk.bw_min, rtol=1e-12, atol=0),
                          bw_high=np.isclose(pk.bw, pk.bw_max, rtol=1e-12, atol=0)).groupby(['prep', 'seeds_set', 'label'])[['C_low', 'C_high', 'bw_low', 'bw_high']].mean().reset_index()
    per_label.insert(0, 'arm', arm)
    return pd.DataFrame(rows), pd.DataFrame(plat), per_label


def edges():
    """The staged edge rule for both arms; writes edge_stages.csv, plateau.csv, edge_shares_by_label.csv, stopped_summary.csv and grids.json."""
    labels = testable('all')
    G = load_inner(labels)
    # RUNBOOK amendment 3: a recorded fit longer than the limit plus 60 seconds means that the process which enforces the limit did not run
    # (frozen node); such a unit is not analysed, it is set aside and refitted on another node
    late = G[(G.cv_max_sec > G.limit_sec + 60) | (G.full_sec > G.limit_sec + 60)]
    assert late.empty, 'units with a recorded fit longer than the limit plus 60 s: ' + str(sorted(set(zip(late['round'], late.unit, late.host))))
    have = {arm: {'C': set(G[G.arm == arm].C.unique()), 'bw': set(G[G.arm == arm].bw_label.unique())} for arm in ('quantum', 'rbf')}
    E, P, BL, final = [], [], [], {}
    for arm in ('quantum', 'rbf'):
        grid = {'C': list(START[arm]['C']), 'bw': list(START[arm]['bw'])}
        used = {k: 0 for k in NEXT[arm]}
        pending, still_open, step = [], [], 0
        while True:
            e, p, bl = read_edges(G, arm, grid)
            for d in (e, p, bl):
                d.insert(0, 'step', step)
            e['grid_C'] = ' '.join(f'{c:g}' for c in sorted(grid['C']))
            e['grid_bandwidth'] = ' '.join(grid['bw'])
            E.append(e); P.append(p); BL.append(bl)
            changed = False
            for (axis, side), vals in NEXT[arm].items():
                ax = 'C' if axis == 'C' else 'bandwidth'
                if not (e[(e.axis == ax) & (e.side == side)].status == 'open').any():
                    continue
                if used[(axis, side)] >= MAX_STAGES:
                    still_open.append(f'{ax} {side}')
                    continue
                v = vals[used[(axis, side)]]
                if v not in have[arm][axis]:
                    if not any(x['axis'] == ax and x['side'] == side for x in pending):
                        pending.append(dict(arm=arm, axis=ax, side=side, value=v))
                    continue
                grid[axis] = grid[axis] + [v]
                used[(axis, side)] += 1
                changed = True
            if not changed:
                break
            step += 1
        final[arm] = dict(C=sorted(grid['C']), bw=grid['bw'], steps=step, further_values_used={f'{a} {s}': n for (a, s), n in used.items()},
                          pending_rounds=pending, open_after_third_value=sorted(set(still_open)))
    E, P, BL = pd.concat(E, ignore_index=True), pd.concat(P, ignore_index=True), pd.concat(BL, ignore_index=True)
    E.to_csv(out('edge_stages.csv'), index=False)
    P.to_csv(out('plateau.csv'), index=False)
    BL.to_csv(out('edge_shares_by_label.csv'), index=False)
    # nodes: host and CPU model of every unit and arm of this run (per round), beside the node of the same unit in the first run
    nd = G.drop_duplicates(['unit', 'round'])[['round', 'label', 'prep', 'model', 'q', 'seed', 'host', 'cpu']].copy()
    nd['family'] = nd.cpu.map(cpu_family)
    first = []
    for r in nd[nd.model.isin(SHARED)].drop_duplicates(['label', 'model', 'q', 'seed']).itertuples():
        h = pd.read_csv(os.path.join(D1_ROOT, 'work', slug(r.label), 'units', f'{r.model}_q{r.q}_s{r.seed}.csv'), usecols=['host', 'cpu'], nrows=1).iloc[0]
        first.append(dict(label=r.label, model=r.model, q=r.q, seed=r.seed, host_first_run=h.host, cpu_first_run=h.cpu, family_first_run=cpu_family(h.cpu)))
    nd = nd.merge(pd.DataFrame(first, columns=['label', 'model', 'q', 'seed', 'host_first_run', 'cpu_first_run', 'family_first_run']), on=['label', 'model', 'q', 'seed'], how='left')
    nd['family_first_run'] = nd.family_first_run.fillna('not in the first run')
    nd.to_csv(out('unit_nodes.csv'), index=False)
    nd.groupby(['round', 'prep', 'family', 'family_first_run']).size().rename('units').reset_index().to_csv(out('node_families.csv'), index=False)
    G['stop'] = G.folds_stopped + G.full_stopped
    G['cap'] = G.folds_capped + G.full_capped
    S = G.groupby(['arm', 'prep', 'C']).agg(grid_points=('stop', 'size'), fits=('stop', lambda x: 6 * len(x)), fits_stopped_at_the_limit=('stop', 'sum'),
                                            replacement_fits_at_the_cap=('cap', 'sum'), points_with_a_stopped_fit=('stop', lambda x: int((x > 0).sum()))).reset_index()
    S['share_fits_stopped'] = S.fits_stopped_at_the_limit / S.fits
    S.insert(0, 'limit_sec', float(G.limit_sec.iloc[0]) if G.limit_sec.nunique() == 1 else np.nan)
    S.to_csv(out('stopped_summary.csv'), index=False)
    final['labels'] = labels
    final['written'] = time.strftime('%Y-%m-%d %H:%M:%S')
    with open(out('grids.json'), 'w') as f:
        json.dump(final, f, indent=1)
    pd.set_option('display.width', 250, 'display.max_columns', 30)
    print(E[['step', 'arm', 'prep', 'seeds_set', 'axis', 'side', 'edge_value', 'share', 'abs_difference', 'status']].to_string())
    print(S.to_string())
    for arm in ('quantum', 'rbf'):
        f = final[arm]
        print(f"EDGE RULE {arm}: final grid C up to {max(f['C']):g} from {min(f['C']):g}, bandwidths {' '.join(f['bw'])}; steps {f['steps']}; "
              f"pending rounds {f['pending_rounds'] or 'none'}; open after the third value {f['open_after_third_value'] or 'none'}")
    return final


def grids():
    f = json.load(open(out('grids.json')))
    if not PARTIAL and not os.environ.get('QFL_E2_ALLOW_PENDING'):
        assert not f['quantum']['pending_rounds'] and not f['rbf']['pending_rounds'], 'the edge rule asks for a further round; fit it and run `edges` again'
    return {a: {'C': [float(c) for c in f[a]['C']], 'bw': list(f[a]['bw'])} for a in ('quantum', 'rbf')}


# ----------------------------------------------------------------------------- picks in the layout of the first run
def unit_arrays(label, prep, m, q, s):
    """Per-row arrays of every grid point of one unit and arm over the finished rounds: {(arm, C, label): (pred, score)}."""
    pts, base = {}, None
    for r in ROUNDS:
        f = os.path.join(STORE, r, slug(label), prep, f'{m}_q{q}_s{s}.npz')
        if not os.path.exists(f):
            continue
        z = np.load(f)
        if base is None:
            base = {'subject': z['subject'], 'y': z['y'], **{k: z[k] for k in z.files if k.startswith('pred_pca:') or k.startswith('score_pca:')}}
        assert np.array_equal(base['subject'], z['subject']) and np.array_equal(base['y'], z['y'])
        for arm, key in (('quantum', 'q'), ('rbf', 'rbf')):
            for j in range(len(z[f'{key}_C'])):
                pts[(arm, float(z[f'{key}_C'][j]), str(z[f'{key}_label'][j]))] = (z[f'{key}_pred'][j], z[f'{key}_score'][j])
    return base, pts


def materialize(prep, labels, models, seeds, gr):
    """Reads the picks of every unit off its grid surface and writes them where the functions of the first run read:
    unit rows U, PCA candidates P, full-embedding candidates F (data frames) and per-row arrays under DERIVED."""
    root = os.path.join(DERIVED, prep)
    D1A.WORK, D1A.STORE = os.path.join(root, 'work'), os.path.join(root, 'private')
    U, P, F = [], [], []
    spec = {'r2_tuned': ('quantum', gr['quantum']), 'svm_rbf_cv': ('rbf', gr['rbf']), 'r2_g1': ('quantum', G1['quantum']), 'rbf_g1': ('rbf', G1['rbf']),
            'r2_C1': ('quantum', {'C': [1.0], 'bw': ['1.0']}), 'svm_rbf_bal': ('rbf', {'C': [1.0], 'bw': ['scale']})}
    for lab in labels:
        L = D1A.layout(lab)
        for d in (L['npz'], L['pca_npz'], L['full_npz']):
            os.makedirs(d, exist_ok=True)
        for m in models:
            for s in seeds:
                src = (os.path.join(WORK, 'r1', slug(lab), 'units', 'full'), os.path.join(STORE, 'r1', slug(lab), 'full')) if m not in ('medsiglip-v2', 'rad-dino') else \
                      (os.path.join(D1_ROOT, 'work', slug(lab), 'units', 'full'), os.path.join(D1_ROOT, 'private', slug(lab), 'full'))
                f = pd.read_csv(os.path.join(src[0], f'{m}_s{s}.csv'))
                f = f[f.classifier.astype(str).str.startswith('full:')].copy()
                f['label'] = lab
                F.append(f)
                dst = os.path.join(L['full_npz'], f'{m}_s{s}.npz')
                if not os.path.exists(dst):
                    shutil.copyfile(os.path.join(src[1], f'{m}_s{s}.npz'), dst)
                for q in QS:
                    d = unit_surface(lab, prep, m, q, s)
                    base, pts = unit_arrays(lab, prep, m, q, s)
                    arrs = {'subject': base['subject'], 'y': base['y']}
                    rows = {}
                    for clf, (arm, g) in spec.items():
                        r = pick(d, arm, g)
                        pr, sc = pts[(arm, float(r.C), r.bw_label)]
                        arrs['pred_' + clf], arrs['score_' + clf] = pr, sc
                        rows[clf] = {'label': lab, 'prep': prep, 'model': m, 'q': q, 'seed': s, 'classifier': clf, 'test_f1': float(r.test_f1), 'test_auc': float(r.test_auc),
                                     'collapse': int(r.collapse), 'n_pred_pos': int(r.n_pred_pos), 'cv_f1': float(r.cv_f1), 'C': float(r.C), 'bw': float(r.bw), 'bw_label': r.bw_label,
                                     'n_sv': int(r.n_sv), 'stopped_fit': int(r.folds_stopped > 0 or r.full_stopped > 0), 'capped_fit': int(r.folds_capped > 0 or r.full_capped > 0),
                                     'gamma_scale': float(r.gamma_scale), 'n_train': int(r.n_train), 'n_test': int(r.n_test), 'train_pos': int(r.train_pos), 'test_pos': int(r.test_pos),
                                     'fold_sig': r.fold_sig, 'host': r.host, 'cpu': r.cpu, 'train_rows_repeated_patient': int(r.train_rows_repeated_patient)}
                    U += list(rows.values())
                    np.savez(os.path.join(L['npz'], f'{m}_q{q}_s{s}.npz'), **arrs)
                    p = pd.read_csv(os.path.join(WORK, 'r1', slug(lab), 'pca', prep, f'{m}_q{q}_s{s}.csv'))
                    assert sorted(p.classifier) == sorted('pca:' + c for c in BC if c != 'svm_rbf') and (p.fold_sig == rows['rbf_g1']['fold_sig']).all()
                    g1 = rows['rbf_g1']
                    p = pd.concat([p, pd.DataFrame([{'label': lab, 'prep': prep, 'model': m, 'q': q, 'seed': s, 'classifier': 'pca:svm_rbf', 'test_f1': g1['test_f1'], 'test_auc': g1['test_auc'],
                                                     'collapse': g1['collapse'], 'cv_f1': g1['cv_f1'], 'hyperparams': f"C={g1['C']};gamma={g1['bw_label']}", 'fold_sig': g1['fold_sig']}])],
                                  ignore_index=True)
                    P.append(p)
                    np.savez(os.path.join(L['pca_npz'], f'{m}_q{q}_s{s}.npz'), subject=base['subject'], y=base['y'], **{k: v for k, v in base.items() if ':' in k},
                             **{'pred_pca:svm_rbf': arrs['pred_rbf_g1'], 'score_pca:svm_rbf': arrs['score_rbf_g1']})
    return pd.DataFrame(U), pd.concat(P, ignore_index=True), pd.concat(F, ignore_index=True)


def tuning_summary(U, best, tag):
    rows = []
    for lab, Ul in [('all labels', U)] + [(l, g) for l, g in U.groupby('label', sort=False)]:
        for clf in ('r2_tuned', 'svm_rbf_cv', 'r2_g1', 'rbf_g1'):
            g = Ul[Ul.classifier == clf]
            base = dict(seeds_set=tag, label=lab, classifier=clf, units=len(g))
            for v, c in g.C.value_counts().sort_index().items():
                rows.append(dict(**base, item='pick_C', value=f'{v:g}', count=int(c), share=c / len(g)))
            for v, c in g.bw_label.astype(str).value_counts().items():
                rows.append(dict(**base, item='pick_bandwidth', value=v, count=int(c), share=c / len(g)))
            for it, v in (('mean_cv_f1', g.cv_f1.mean()), ('mean_test_f1', g.test_f1.mean()), ('cv_minus_test_f1', (g.cv_f1 - g.test_f1).mean())):
                rows.append(dict(**base, item=it, value=f'{v:.4f}'))
            rows.append(dict(**base, item='picks_with_a_stopped_fit', value=str(int(g.stopped_fit.sum())), count=int(g.stopped_fit.sum()), share=float(g.stopped_fit.mean())))
        for clf in MINE:
            g = Ul[Ul.classifier == clf]
            rows.append(dict(seeds_set=tag, label=lab, classifier=clf, units=len(g), item='fits_with_no_positive_prediction_or_f1_zero', value=str(int(g.collapse.sum())),
                             count=int(g.collapse.sum()), share=float(g.collapse.mean())))
            rows.append(dict(seeds_set=tag, label=lab, classifier=clf, units=len(g), item='mean_test_f1_all_cells', value=f'{g.test_f1.mean():.4f}'))
        bl = [k for (kind, l, m, q, s), k in best.items() if kind == 'pool' and (lab == 'all labels' or l == lab)]
        for v, c in pd.Series([k[2] for k in bl]).value_counts().items():
            rows.append(dict(seeds_set=tag, label=lab, classifier='best classical of ten', units=len(bl), item='pick_candidate', value=v, count=int(c), share=c / len(bl)))
    return pd.DataFrame(rows)


def repro_check(U, P, tag):
    """Transductive arm, the two shared encoders: the picks on the grids of the first run and the PCA candidates of this
    run against the tracked unit rows of the first run."""
    A = pd.read_csv(os.path.join(D1_DIR, PREFIX[tag] + 'all_results.csv'), dtype={'q': str})
    A = A[A.q != 'full'].assign(q=lambda x: x.q.astype(int))
    rows = []
    pairs = [('r2_g1', 'r2_tuned', U), ('rbf_g1', 'svm_rbf_cv', U), ('r2_C1', 'r2_C1', U), ('svm_rbf_bal', 'svm_rbf_bal', U)] + [('pca:' + c, 'pca:' + c, P) for c in BC if c != 'svm_rbf']
    for mine, theirs, tab in pairs:
        a = tab[(tab.classifier == mine) & tab.model.isin(SHARED)].set_index(['label', 'model', 'q', 'seed'])
        b = A[A.classifier == theirs].set_index(['label', 'model', 'q', 'seed'])
        idx = a.index.intersection(b.index)
        a, b = a.loc[idx], b.loc[idx]
        d = (a.test_f1 - b.test_f1).abs()
        r = dict(seeds_set=tag, this_run=mine, first_run=theirs, rows_this_run=len(a), rows_compared=len(idx), rows_differing_f1=int((d > 1e-12).sum()), max_abs_diff_f1=float(d.max()),
                 max_abs_diff_auc=float((a.test_auc - b.test_auc).abs().max()), max_abs_diff_cv_f1=float((a.cv_f1 - b.cv_f1).abs().max()),
                 max_abs_diff_of_a_cell_mean_f1=float((a.test_f1 - b.test_f1).groupby(level=['label', 'model', 'q']).mean().abs().max()))
        if mine in ('r2_g1', 'rbf_g1'):
            r['picks_differing'] = int((~(np.isclose(a.C.astype(float), b.C.astype(float)) & np.isclose(a.bw.astype(float), b.bw.astype(float), rtol=1e-9))).sum())
        rows.append(r)
    return pd.DataFrame(rows)


def analyse(arm):
    gr = grids()
    seeds, labels = SEEDS[arm], testable(arm)
    D1R = {}
    for prep in PREPS:
        t0 = time.time()
        pre = f'{prep}_{PREFIX[arm]}'
        U, P, F = materialize(prep, labels, ENCODERS, seeds, gr)
        best = D1A.best_candidates(P, F, labels, ENCODERS, QS, seeds)
        boot = D1A.Boot(labels, ENCODERS, QS, seeds)
        T, LE, LL, OV, QL, CNT = D1A.tables(labels, ENCODERS, QS, seeds, U, P, F, best, boot)
        tabs = [('cells', T), ('label_encoder_level', LE), ('label_level', LL), ('overall_level', OV), ('q_level', QL), ('counts', CNT)]
        sh = [m for m in SHARED if m in ENCODERS]
        if len(sh) >= 1 and len(sh) < len(ENCODERS) or PARTIAL:           # the family of the two shared encoders, on the universe of the first run
            Us, Ps, Fs = U[U.model.isin(sh)], P[P.model.isin(sh)], F[F.model.isin(sh)]
            bests = {k: v for k, v in best.items() if k[2] in sh}
            T2, LE2, LL2, OV2, QL2, CNT2 = D1A.tables(labels, sh, QS, seeds, Us, Ps, Fs, bests, D1A.Boot(labels, sh, QS, seeds))
            tabs += [('label_level_shared', LL2), ('overall_level_shared', OV2)]
        for name, tab in tabs:
            tab.insert(0, 'seeds_set', arm)
            tab.insert(0, 'prep', prep)
            tab.to_csv(out(pre + name + '.csv'), index=False)
        Fq = F.copy()
        Fq['q'] = 'full'
        allr = pd.concat([U, P, Fq], ignore_index=True)
        allr['q'] = allr.q.astype(str)
        keep = ['label', 'model', 'q', 'seed', 'classifier', 'test_f1', 'test_auc', 'collapse', 'cv_f1', 'C', 'bw', 'bw_label', 'n_sv', 'stopped_fit', 'capped_fit', 'gamma_scale',
                'hyperparams', 'n_train', 'n_test', 'train_pos', 'test_pos', 'fold_sig']
        allr[[c for c in keep if c in allr.columns]].sort_values(['label', 'model', 'q', 'seed', 'classifier']).to_csv(out(pre + 'all_results.csv'), index=False)
        tuning_summary(U, best, arm).to_csv(out(pre + 'tuning_summary.csv'), index=False)
        a = pd.concat([U[['label', 'model', 'seed', 'fold_sig']], P[['label', 'model', 'seed', 'fold_sig']]], ignore_index=True)
        fc = a.groupby(['label', 'model', 'seed']).fold_sig.agg(sigs='nunique', sig='first').reset_index()
        assert (fc.sigs == 1).all() and (U.train_rows_repeated_patient == 0).all()
        D1R[prep] = fc
        fc.groupby(['label', 'model']).agg(seeds=('seed', 'nunique'), max_fold_signatures_per_seed=('sigs', 'max')).reset_index().assign(
            cpu_types_overall=U.cpu.nunique()).to_csv(out(pre + 'fold_check.csv'), index=False)
        if prep == 'transductive' and arm in ('disc', 'holdout') and (not PARTIAL or TEST_REPRO):
            repro_check(U, P, arm).to_csv(out(PREFIX[arm] + 'repro_check.csv'), index=False)
        write_summary(prep, arm, labels, LL, LE, OV, CNT, len(boot.subj))
        shutil.rmtree(os.path.join(DERIVED, prep), ignore_errors=True)
        print(f'{arm} {prep}: done, {len(labels)} labels, {len(boot.subj)} test patients resampled, {time.time() - t0:.0f}s', flush=True)
    m = D1R['train_only'].merge(D1R['transductive'], on=['label', 'model', 'seed'], suffixes=('_a', '_b'))
    assert (m.sig_a == m.sig_b).all(), 'the fold signature differs between the preprocessing arms'


def write_summary(prep, arm, labels, LL, LE, OV, CNT, n_subj):
    f4, fp = '{:+.4f}', '{:.4f}'
    num = {'mean_first': fp, 'mean_second': fp, 'mean_delta': f4, 'two_lo90': f4, 'two_hi90': f4, 'p_signflip_two_sided': fp, 'p_holm': fp}
    L = [f'# Finding labels, wide grids: {prep}, {arm}, seeds {SEEDS[arm][0]} to {SEEDS[arm][-1]} (generated by analyze.py, aggregates only)', '',
         f'Labels: {", ".join(labels)}. Encoders: {", ".join(ENCODERS)}. Test patients resampled: {n_subj}. Difference = first model minus second, paired by seed, averaged over the cells of the group. '
         'Interval = two-level patient-cluster bootstrap, 90 percent, 2,000 resamples. Holm per contrast: over the labels, over the label and encoder groups, over the two primary contrasts.', '']
    for metric in ('f1', 'auc'):
        L += [f'## Primary contrasts, all labels together, {metric}', '']
        L += md(OV[(OV.metric == metric) & OV.contrast.isin(PRIMARY)], ['contrast', 'first', 'second', 'n_cells', 'mean_first', 'mean_second', 'mean_delta', 'two_lo90', 'two_hi90', 'wins', 'losses',
                                                                         'p_signflip_two_sided', 'p_holm', 'verdict'], num)
        L += ['', f'## Primary contrasts by label, {metric}', '']
        L += md(LL[(LL.metric == metric) & LL.contrast.isin(PRIMARY)], ['contrast', 'label', 'n_cells', 'mean_first', 'mean_second', 'mean_delta', 'two_lo90', 'two_hi90', 'wins', 'losses',
                                                                         'p_signflip_two_sided', 'p_holm', 'verdict', 'encoders_positive'], num)
        L += ['', f'## Primary contrasts by label and encoder, {metric}', '']
        L += md(LE[(LE.metric == metric) & LE.contrast.isin(PRIMARY)], ['contrast', 'label', 'model', 'n_cells', 'mean_delta', 'two_lo90', 'two_hi90', 'wins', 'losses', 'p_holm', 'verdict'], num)
        L += ['', f'## Other contrasts by label, {metric} (no reading)', '']
        L += md(LL[(LL.metric == metric) & ~LL.contrast.isin(PRIMARY)], ['contrast', 'role', 'label', 'first', 'second', 'mean_delta', 'two_lo90', 'two_hi90', 'wins', 'losses', 'p_holm', 'verdict'], num)
        L += ['']
    with open(out(f'{prep}_{PREFIX[arm]}summary.md'), 'w') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L[:22]))


# ----------------------------------------------------------------------------- freeze, replication
def freeze_files():
    fs = [f'{p}_{s}' for p in PREPS for s in FREEZE_SUFFIX] + ['repro_check.csv', 'grids.json', 'edge_stages.csv']
    return [f for f in fs if os.path.exists(out(f))]


def freeze():
    fr = {'written': time.strftime('%Y-%m-%d %H:%M:%S'), 'note': 'checksums of the tables of seeds 0 to 9 and of the grids fixed by the edge rule; holdout, pooled20 and compare refuse to run if a file differs',
          'files': {f: md5(out(f)) for f in freeze_files()}}
    with open(out('freeze.json'), 'w') as f:
        json.dump(fr, f, indent=1)
    print(json.dumps(fr, indent=1))


def check_freeze():
    assert os.path.exists(out('freeze.json')), 'no freeze.json: the tables of seeds 0 to 9 must be frozen (and committed) before seeds 10 to 19 are read'
    for f, h in json.load(open(out('freeze.json')))['files'].items():
        assert md5(out(f)) == h, f'{f} differs from the frozen file'


def rep_word(a, b, metric):
    if a == b and a in ('ahead', 'behind', 'level'):
        return a
    if metric != 'f1' and a == b:
        return a
    return 'not settled'


def compare():
    rows = []
    for prep in PREPS:
        for level, name, keys in (('label', 'label_level', ['metric', 'contrast', 'label']), ('label, two shared encoders', 'label_level_shared', ['metric', 'contrast', 'label']),
                                  ('label and encoder', 'label_encoder_level', ['metric', 'contrast', 'label', 'model']), ('all labels together', 'overall_level', ['metric', 'contrast']),
                                  ('all labels together, two shared encoders', 'overall_level_shared', ['metric', 'contrast'])):
            if not os.path.exists(out(f'{prep}_{name}.csv')):
                continue
            A, H = pd.read_csv(out(f'{prep}_{name}.csv')), pd.read_csv(out(f'{prep}_holdout_{name}.csv'))
            M = A.merge(H, on=keys, how='outer', suffixes=('_disc', '_hold'))
            for _, r in M.iterrows():
                tested = not level.startswith('all labels') or r.contrast in PRIMARY
                va = r.verdict_disc if isinstance(r.verdict_disc, str) else ('not testable' if tested else '')
                vb = r.verdict_hold if isinstance(r.verdict_hold, str) else ('not testable' if tested else '')
                w = rep_word(va, vb, r.metric) if (va or vb) else ''
                d = dict(prep=prep, level=level, metric=r.metric, contrast=r.contrast, role=D1A.ROLE[r.contrast], label=r.get('label', 'all labels'), model=r.get('model', 'all encoders of the level'),
                         verdict_disc=va, verdict_hold=vb, word=w)
                for s in ('disc', 'hold'):
                    for c in ('n_cells', 'mean_first', 'mean_second', 'mean_delta', 'two_lo90', 'two_hi90', 'wins', 'losses', 'p_signflip_two_sided', 'p_holm'):
                        d[f'{c}_{s}'] = r[f'{c}_{s}']
                    if level.startswith('label') and level != 'label and encoder':
                        d[f'encoders_positive_{s}'] = r[f'encoders_positive_{s}']
                if level == 'label':
                    every = bool(r.encoders_positive_disc == r.encoders_disc and r.encoders_positive_hold == r.encoders_hold) if w == 'ahead' else False
                    d['positive_in_every_encoder_in_both_seed_sets'] = every if w == 'ahead' else ''
                    d['lead'] = bool(r.metric == 'f1' and r.contrast == 'T-best' and w == 'ahead' and every)
                    d['word_detail'] = ('ahead on average, not in every encoder' if (w == 'ahead' and not every) else w) if w != 'not settled' else f'not settled: {va} on seeds 0 to 9, {vb} on seeds 10 to 19'
                rows.append(d)
    REP = pd.DataFrame(rows)
    ag = []
    for prep in PREPS:
        A, H = pd.read_csv(out(f'{prep}_cells.csv')), pd.read_csv(out(f'{prep}_holdout_cells.csv'))
        M = A.merge(H, on=['metric', 'contrast', 'label', 'model', 'q'], suffixes=('_disc', '_hold'))
        for (metric, con, lab), g in M.groupby(['metric', 'contrast', 'label'], sort=False):
            ag.append(dict(prep=prep, level='label', metric=metric, contrast=con, label=lab, cells_in_both_seed_sets=len(g), cells_same_verdict=int((g.verdict_disc == g.verdict_hold).sum()),
                           cells_ahead_in_one_behind_in_other=int((((g.verdict_disc == 'ahead') & (g.verdict_hold == 'behind')) | ((g.verdict_disc == 'behind') & (g.verdict_hold == 'ahead'))).sum())))
    REP = REP.merge(pd.DataFrame(ag), on=['prep', 'level', 'metric', 'contrast', 'label'], how='left')
    REP.to_csv(out('replication.csv'), index=False)
    AN = REP[(REP.metric == 'f1') & REP.contrast.isin(PRIMARY)].copy()
    AN.insert(0, 'comparator', AN.contrast.map(COMPARATOR))
    AN.to_csv(out('answer.csv'), index=False)
    cnt = []
    for prep in PREPS:
        for metric in ('f1', 'auc'):
            for con in PRIMARY:
                g = REP[(REP.prep == prep) & (REP.level == 'label') & (REP.metric == metric) & (REP.contrast == con)]
                d = dict(prep=prep, metric=metric, contrast=con, comparator=COMPARATOR[con], labels=len(g))
                for w in ('ahead', 'level', 'behind', 'not settled') if metric == 'f1' else ('ahead', 'not separated', 'behind', 'not settled'):
                    d['labels_' + w.replace(' ', '_')] = int((g.word == w).sum())
                    for s in ('disc', 'hold'):
                        d[f'labels_{w.replace(" ", "_")}_{s}'] = int((g[f'verdict_{s}'] == w).sum())
                d['labels_lead'] = int(g.lead.sum())
                cnt.append(d)
    CN = pd.DataFrame(cnt)
    CN.to_csv(out('answer_counts.csv'), index=False)
    # the label-level families of the two shared encoders on the grids of the first run, transductive arm, against the tables of the first run
    if not PARTIAL or TEST_REPRO:
        fr = []
        for s, pf in (('disc', ''), ('hold', 'holdout_')):
            mine = pd.read_csv(out(f'transductive_{pf}label_level_shared.csv'))
            st = pd.read_csv(os.path.join(D1_DIR, pf + 'label_level.csv'))
            for g1, t in (('G1-rbf', 'T-rbf'), ('G1-best', 'T-best')):
                for metric in ('f1', 'auc'):
                    for lab in mine.label.unique():
                        a = mine[(mine.metric == metric) & (mine.contrast == g1) & (mine.label == lab)].iloc[0]
                        b = st[(st.metric == metric) & (st.contrast == t) & (st.label == lab)].iloc[0]
                        fr.append(dict(seeds_set=s, metric=metric, contrast_this_run=g1, contrast_first_run=t, label=lab, mean_delta_this_run=a.mean_delta, mean_delta_first_run=b.mean_delta,
                                       abs_diff_mean_delta=abs(a.mean_delta - b.mean_delta), abs_diff_two_lo90=abs(a.two_lo90 - b.two_lo90), abs_diff_two_hi90=abs(a.two_hi90 - b.two_hi90),
                                       abs_diff_p_holm=abs(a.p_holm - b.p_holm), verdict_this_run=a.verdict, verdict_first_run=b.verdict, same_verdict=bool(a.verdict == b.verdict)))
        pd.DataFrame(fr).to_csv(out('family_repro_check.csv'), index=False)
    pd.set_option('display.width', 250, 'display.max_columns', 40)
    print(AN[AN.level.isin(['label', 'all labels together'])][['prep', 'comparator', 'level', 'label', 'verdict_disc', 'verdict_hold', 'word', 'mean_delta_disc', 'two_lo90_disc', 'two_hi90_disc',
                                                              'p_holm_disc', 'mean_delta_hold', 'two_lo90_hold', 'two_hi90_hold', 'p_holm_hold']].to_string())
    print(CN.to_string())
    lead = REP[(REP.level == 'label') & (REP.lead == True)]                      # noqa: E712
    print('labels with a lead (ahead of the best classical model in both seed sets, positive in every encoder):',
          '; '.join(f'{r.label} ({r.prep})' for r in lead.itertuples()) if len(lead) else 'none')


if __name__ == '__main__':
    mode = sys.argv[1]
    pd.set_option('display.width', 250, 'display.max_columns', 40)
    os.makedirs(OUT, exist_ok=True)
    try:
        if mode == 'edges':
            edges()
        elif mode == 'disc':
            analyse('disc')
        elif mode == 'freeze':
            freeze()
        elif mode in ('holdout', 'pooled20'):
            check_freeze()
            analyse(mode)
        elif mode == 'compare':
            check_freeze()
            compare()
        else:
            sys.exit('unknown mode')
    finally:
        shutil.rmtree(DERIVED, ignore_errors=True)
    print(f'analyze {mode} finished')
