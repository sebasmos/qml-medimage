#!/usr/bin/env python
"""analyze.py: the edge rule and the family statistics of the extended quantum grid (RUNBOOK sections 1 to 7).
Aggregates only are written and printed. Per-row predictions are read from the private stores on the cluster.

  python analyze.py edges      the edge rule on every grid, from inner-CV values only (edge_stages.csv, plateau.csv,
                               stopped_summary.csv); says whether the rule asks for a further value of C
  python analyze.py analyze    the same, then the picks, the families on every reported grid, the readings and checks

The family statistics are those of results/2026-11_bands_two_repetition_widegrid/analyze.py (its function `analyse`,
imported and called): the pick on a grid of this run takes the place of `r2_wide`; every other model, the best
classical model and the bootstrap come from the stores that the wide-grid run used. Model names of the per-unit files
of that run (q_rep, qsvm_bal, ...) are renamed in every table written here (r2_rep, r2_C1, ...); the pick on
Grid(k, j) is `r2_k<k>j<j>`.
"""
import glob
import importlib.util
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.dirname(HERE)
ROOT = os.environ.get('QFL_E1_ROOT', '/orcd/pool/005/sebasmos/qfl_two_rep/e1')
WORK, STORE = os.path.join(ROOT, 'work'), os.path.join(ROOT, 'private')
OUT = os.environ.get('QFL_E1_OUT', HERE)
D2_DIR = os.path.join(RESULTS, '2026-11_bands_two_repetition_widegrid')
ROUNDS = ['r1', 'r2', 'r3', 'r4']                       # r1: C up to 10,000; each later round one further value of C
C_STAGE = [1e4, 1e5, 1e6, 1e7]
B_STAGE = [1 / 16, 1 / 32, 1 / 64, 1 / 128]
EDGE_MAX, FLAT = 0.10, 0.001


def load_script(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


D2A = load_script('d2_analyze', os.path.join(D2_DIR, 'analyze.py'))        # reads QFL_D2_ROOT and QFL_D2_PARTIAL
WA = D2A.WA
D2A.OUT = WA.OUT = OUT                                                     # nothing of this file is written into the stored folder
PREPS, METRICS, SEEDS, CELLS = D2A.PREPS, D2A.METRICS, D2A.SEEDS, D2A.CELLS
ALPHA, LEVEL = D2A.ALPHA, D2A.LEVEL
Q_ORDER = [(float(C), float(b)) for C, b in WA.RUN.Q_WIDE]                 # candidate order of the stored 42-point grid
Q_SET = set(Q_ORDER)
RENAME = dict(D2A.RENAME)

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


def out(name):
    return os.path.join(OUT, name)


def tag(k, j):
    return f'k{k}j{j}'


# ----------------------------------------------------------------------------- loading
def load_grid():
    """Grid rows of every finished round: one row per (arm, unit, C, beta)."""
    rows, rounds = [], []
    for rnd in ROUNDS:
        fs = [os.path.join(WORK, rnd, 'grid', p, f'{m}_q{q}_s{s}.csv') for p in PREPS for (m, q) in CELLS for s in SEEDS['pooled20']]
        have = [os.path.exists(f) for f in fs]
        if not any(have):
            break
        assert all(have), f'round {rnd} is incomplete: {sum(have)} of {len(fs)} unit files'
        d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
        d['round'] = rnd
        rows.append(d)
        rounds.append(rnd)
    G = pd.concat(rows, ignore_index=True)
    # RUNBOOK amendment 3: a recorded fit longer than the limit plus 60 seconds means that the process which enforces the limit did not run
    # (frozen node); such a unit is not analysed, it is set aside and refitted on another node
    late = G[(G.cv_max_sec > G.limit_sec + 60) | (G.full_sec > G.limit_sec + 60)]
    assert late.empty, 'units with a recorded fit longer than the limit plus 60 s: ' + str(sorted(set(zip(late['round'], late.prep, late.model, late.q, late.seed, late.host))))
    n = G.groupby(['prep', 'model', 'q', 'seed']).size()
    assert (n == 9 * (7 + len(rounds) - 1)).all(), 'a unit lacks a grid point'
    assert not G.duplicated(['prep', 'model', 'q', 'seed', 'C', 'bw']).any()
    return G, len(rounds) - 1                                             # J: number of further values of C that were fitted


def in_grid(G, k, j):
    return G[(G.bw >= B_STAGE[k] - 1e-12) & (G.C <= C_STAGE[j] * (1 + 1e-9))]


def order_of(g):
    """Candidate order: the stored 42 points in the stored order, then the added points with C ascending and bandwidth
    descending."""
    pts = set(zip(g.C.astype(float), g.bw.astype(float)))
    return [p for p in Q_ORDER if p in pts] + sorted([p for p in pts if p not in Q_SET], key=lambda p: (p[0], -p[1]))


def picks_on(G, k, j, without_stopped=False):
    """The inner-CV pick of every unit on Grid(k, j): the first maximum of the inner-CV F1 in the candidate order."""
    g = in_grid(G, k, j)
    if without_stopped:
        g = g[(g.folds_stopped == 0) & (g.full_stopped == 0)]
    rec = []
    for (prep, m, q, s), u in g.groupby(['prep', 'model', 'q', 'seed'], sort=False):
        v = u.set_index([u.C.astype(float), u.bw.astype(float)])
        o = order_of(u)
        r = v.loc[o[int(np.argmax([v.loc[p, 'cv_f1'] for p in o]))]]
        rec.append(dict(prep=prep, model=m, q=q, seed=s, grid=tag(k, j), C=float(r.C), bw=float(r.bw), cv_f1=float(r.cv_f1), test_f1=float(r.test_f1),
                        test_auc=float(r.test_auc), collapse=int(r.collapse), n_sv=int(r.n_sv), stopped_fit=int(r.folds_stopped > 0 or r.full_stopped > 0),
                        capped_fit=int(r.folds_capped > 0 or r.full_capped > 0), round=r['round'], fold_sig=r.fold_sig, gamma_scale=float(r.gamma_scale)))
    return pd.DataFrame(rec)


# ----------------------------------------------------------------------------- the edge rule (inner-CV values only)
def edge_table(G, grids):
    E, P = [], []
    for (k, j) in grids:
        g = in_grid(G, k, j)
        pk = picks_on(G, k, j)
        cs, bs = sorted(g.C.unique()), sorted(g.bw.unique())
        for ss, seeds in SEEDS.items():
            if ss == 'pooled20':
                continue
            for prep in PREPS:
                gg, pp = g[(g.prep == prep) & g.seed.isin(seeds)], pk[(pk.prep == prep) & pk.seed.isin(seeds)]
                mean = {}
                for axis, col in (('C', 'C'), ('bandwidth', 'bw')):
                    mean[axis] = gg.groupby(['model', 'q', 'seed', col]).cv_f1.max().groupby(col).mean()
                    for v, x in mean[axis].items():
                        P.append(dict(grid=tag(k, j), seeds_set=ss, prep=prep, axis=axis, value=float(v), units=len(pp), mean_best_cv_f1=float(x)))
                for axis, side, vals, col in (('C', 'low', cs, 'C'), ('C', 'high', cs[::-1], 'C'), ('bandwidth', 'low', bs, 'bw'), ('bandwidth', 'high', bs[::-1], 'bw')):
                    share = float(np.isclose(pp[col], vals[0], rtol=1e-9).mean())
                    a, b = float(mean[axis].loc[vals[0]]), float(mean[axis].loc[vals[1]])
                    flat = abs(a - b) < FLAT
                    E.append(dict(grid=tag(k, j), k=k, j=j, seeds_set=ss, prep=prep, arm='quantum', axis=axis, side=side, edge_value=float(vals[0]), next_value=float(vals[1]),
                                  units=len(pp), picks_on_edge=int(np.isclose(pp[col], vals[0], rtol=1e-9).sum()), share=share, mean_best_cv_f1_edge=a,
                                  mean_best_cv_f1_next=b, abs_difference=abs(a - b), within_0_10=bool(share <= EDGE_MAX), flat=bool(flat),
                                  status='closed (share)' if share <= EDGE_MAX else 'closed (flat)' if flat else 'open'))
    return pd.DataFrame(E), pd.DataFrame(P)


def stopped_summary(G, J):
    rows = []
    fs = []
    for rnd in ROUNDS[:J + 1]:
        for prep in PREPS:
            for f in sorted(glob.glob(os.path.join(WORK, rnd, 'fits', prep, '*.csv'))):
                d = pd.read_csv(f)
                d['prep'], d['unit'] = prep, os.path.basename(f)[:-4]
                fs.append(d)
    F = pd.concat(fs, ignore_index=True)
    for (prep, C), g in F.groupby(['prep', 'C']):
        rows.append(dict(prep=prep, C=float(C), fits=len(g), fits_stopped_at_the_limit=int(g.stopped.sum()), share_stopped=float(g.stopped.mean()),
                         replacement_fits_at_the_cap=int(g.hit_cap.sum()), median_sec=float(g.sec.median()), p99_sec=float(np.percentile(g.sec, 99)), max_sec=float(g.sec.max()),
                         max_iterations=int(g.n_iter.max()), units_with_a_stopped_fit=int(g[g.stopped == 1].unit.nunique())))
    S = pd.DataFrame(rows)
    S.insert(0, 'limit_sec', float(G.limit_sec.iloc[0]) if G.limit_sec.nunique() == 1 else np.nan)
    return S


def edges(G, J):
    grids = [(0, 0)] + [(k, J) for k in range(4) if (k, J) != (0, 0)] + [(3, j) for j in range(J)]
    E, P = edge_table(G, grids)
    E.to_csv(out('edge_stages.csv'), index=False)
    P.to_csv(out('plateau.csv'), index=False)
    S = stopped_summary(G, J)
    S.to_csv(out('stopped_summary.csv'), index=False)
    pd.set_option('display.width', 250, 'display.max_columns', 30)
    print(E[['grid', 'seeds_set', 'prep', 'axis', 'side', 'edge_value', 'share', 'abs_difference', 'status']].to_string())
    print(S.to_string())
    top = E[(E.grid == tag(3, J)) & (E.axis == 'C') & (E.side == 'high')]
    open_c = bool((top.status == 'open').any())
    others = E[(E.grid == tag(3, J)) & ~((E.axis == 'C') & (E.side == 'high')) & (E.status == 'open')]
    if open_c and J < 3:
        print(f'EDGE RULE: the largest C ({C_STAGE[J]:g}) is open on Grid(3, {J}); the rule asks for a further round with C = {C_STAGE[J + 1]:g}')
    elif open_c:
        print(f'EDGE RULE: the largest C ({C_STAGE[J]:g}) is still open after its third further value; reported as open')
    else:
        print(f'EDGE RULE: the largest C ({C_STAGE[J]:g}) is closed on Grid(3, {J}); no further value of C; the extended grid is Grid(3, {J})')
    if len(others):
        print('other edges open on the extended grid:', '; '.join(f'{r.axis} {r.side} {r.seeds_set} {r.prep} share {r.share:.3f}' for r in others.itertuples()))
    return E, grids


# ----------------------------------------------------------------------------- families
class Boot2(WA.Boot):
    """The bootstrap of the wide-grid analysis; the per-row arrays of the wide-grid run are extended by the picks of
    this run (same test rows and labels, asserted)."""
    EXTRA = {}

    def load(self, key, seed):
        src, name, _ = key
        k = (src, name, seed)
        if k not in self.npz:
            d = super().load(key, seed)
            if src == 'mine':
                d = dict(d)
                d.update(Boot2.EXTRA[(self.prep, name, seed)])
                self.npz[k] = d
        return self.npz[k]


def build_extra(PK, U2):
    """Per unit and arm: test predictions and decision values of the pick on every reported grid, read from the private
    store of this run; and their unit rows appended to the unit rows of the wide-grid run."""
    rows = []
    cache = {}
    for r in PK.itertuples():
        name = f'{r.model}_q{r.q}'
        key = (r.prep, name, r.seed)
        ck = (r.round, r.prep, name, r.seed)
        if ck not in cache:
            cache[ck] = np.load(os.path.join(STORE, r.round, r.prep, f'{name}_s{r.seed}.npz'))
        z = cache[ck]
        i = int(np.flatnonzero(np.isclose(z['C'], r.C, rtol=1e-9) & np.isclose(z['bw'], r.bw, rtol=1e-12))[0])
        ref = np.load(os.path.join(WA.STORE, r.prep, f'{name}_s{r.seed}.npz'))
        assert np.array_equal(ref['subject'], z['subject']) and np.array_equal(ref['y'], z['y']), f'{key}: test rows differ from the wide-grid run'
        clf = 'q_' + r.grid
        Boot2.EXTRA.setdefault(key, {}).update({'pred_' + clf: z['pred'][i], 'score_' + clf: z['score'][i]})
        rows.append(dict(prep=r.prep, model=r.model, q=r.q, seed=r.seed, classifier=clf, test_f1=r.test_f1, test_auc=r.test_auc, cv_f1=r.cv_f1, C=r.C, bw=r.bw,
                         bw_label=repr(r.bw), collapse=r.collapse, n_sv=r.n_sv, fold_sig=r.fold_sig))
    return pd.concat([U2, pd.DataFrame(rows)], ignore_index=True)


def fams_for(grids):
    F = []
    for (k, j) in grids:
        t, q = tag(k, j), 'q_' + tag(k, j)
        F += [(f'wide headline@{t}', f'W-rbf@{t}', q, 'rbf_wide'), (f'wide headline@{t}', f'DW-q@{t}', q, 'q_rep'), (f'wide headline@{t}', f'DW-rbf@{t}', 'rbf_wide', 'rbf_rep'),
              (f'wide secondary@{t}', f'R-rbf@{t}', 'q_rep', 'rbf_rep'), (f'wide secondary@{t}', f'Wq-rep@{t}', q, 'rbf_rep'),
              (f'wide secondary@{t}', f'U-rbfw@{t}', 'qsvm_bal', 'rbf_wide'), (f'wide secondary@{t}', f'U025-rbfw@{t}', 'qsvm_bal_b0.25', 'rbf_wide'),
              (f'wide secondary@{t}', f'W-pool@{t}', q, 'best:pool')]
        if (k, j) != (0, 0):
            F.append((f'descriptive@{t}', f'DE-q@{t}', q, 'q_k0j0'))
    return F


def lead_word(a, b):
    if a == b and a in ('ahead', 'behind', 'level'):
        return a
    if {a, b} <= {'level', 'not settled'}:
        return 'not settled (no difference detected)'
    return 'not settled (not replicated)'


def outcome(wr, wp):
    """The outcome of RUNBOOK section 5 from the words of W-rbf and W-pool over the two seed sets."""
    o = []
    if wr == 'level' and wp == 'behind':
        return 'unchanged'
    o.append({'ahead': 'ahead of the tuned RBF SVM', 'behind': 'behind the tuned RBF SVM', 'level': 'level with the tuned RBF SVM'}.get(wr, wr + ' against the tuned RBF SVM'))
    o.append('behind the best classical model' if wp == 'behind' else 'change against the best classical model: ' + wp)
    return '; '.join(o)


def renamed(df):
    df = df.copy()
    for c in ('classifier', 'first', 'second'):
        if c in df.columns:
            df[c] = df[c].replace(RENAME).astype(str).str.replace(r'^q_(k\dj\d)$', r'r2_\1', regex=True)
    return df


def analyze(G, J):
    E, grids = edges(G, J)
    ext = tag(3, J)
    PK = pd.concat([picks_on(G, k, j) for (k, j) in grids], ignore_index=True)
    PKn = pd.concat([picks_on(G, k, j, without_stopped=True) for (k, j) in grids], ignore_index=True)
    PK.drop(columns=['fold_sig']).to_csv(out('picks.csv'), index=False)
    U2, _ = D2A.load_units()                                              # unit rows of the wide-grid run
    # checks against the wide-grid run: fold signatures, and Grid(0, 0) of this run against its 42-point grid
    ref = U2[U2.classifier == 'q_wide'].set_index(['prep', 'model', 'q', 'seed'])
    p0 = PK[PK.grid == 'k0j0'].set_index(['prep', 'model', 'q', 'seed'])
    assert len(p0) == len(ref) and (p0.fold_sig == ref.loc[p0.index].fold_sig).all(), 'a fold signature differs from the wide-grid run'
    pd.DataFrame([dict(units=len(p0), units_with_the_fold_signature_of_the_wide_grid_run=int((p0.fold_sig == ref.loc[p0.index].fold_sig).sum()))]).to_csv(out('fold_check.csv'), index=False)
    # nodes: host and CPU model of every unit and arm, this run (per round) beside the wide-grid run
    nd = G.groupby(['round', 'prep', 'model', 'q', 'seed'], sort=False).agg(host=('host', 'first'), cpu=('cpu', 'first')).reset_index()
    nd['family'] = nd.cpu.map(cpu_family)
    nd = nd.join(ref[['host', 'cpu']].rename(columns={'host': 'host_wide_grid_run', 'cpu': 'cpu_wide_grid_run'}), on=['prep', 'model', 'q', 'seed'])
    nd['family_wide_grid_run'] = nd.cpu_wide_grid_run.map(cpu_family)
    nd['same_family'] = (nd.family == nd.family_wide_grid_run) & (nd.family != 'not surveyed')
    nd.to_csv(out('unit_nodes.csv'), index=False)
    nd.groupby(['round', 'family', 'family_wide_grid_run']).size().rename('units_and_arms').reset_index().to_csv(out('node_families.csv'), index=False)
    g0 = in_grid(G, 0, 0)
    hard = g0[(g0.folds_stopped > 0) | (g0.full_stopped > 0)].groupby(['prep', 'model', 'q', 'seed']).size()
    rc = []
    for prep in PREPS:
        a, b = p0.loc[prep], ref.loc[prep].loc[p0.loc[prep].index]
        same = np.isclose(a.C, b.C.astype(float)) & np.isclose(a.bw, b.bw.astype(float), rtol=1e-9)
        d = (a.test_f1 - b.test_f1).abs()
        rc.append(dict(reference='results/2026-11_bands_two_repetition_widegrid, pick on the 42-point grid (r2_wide)', prep=prep, units=len(a),
                       picks_differing=int((~same).sum()), units_differing_f1=int((d > 1e-12).sum()), max_abs_diff_f1=float(d.max()),
                       max_abs_diff_cv_f1=float((a.cv_f1 - b.cv_f1).abs().max()), mean_f1_this_run=float(a.test_f1.mean()), mean_f1_stored=float(b.test_f1.mean()),
                       units_with_a_stopped_fit_on_this_grid=int(prep in hard.index.get_level_values(0) and len(hard.loc[prep]))))
    # families on every reported grid
    U = build_extra(PK, U2)
    D2A.FAMS = fams_for(grids)
    WA.Boot = Boot2
    Rrep = WA.load_reported()
    Ts, FLs = [], []
    for ss in SEEDS:
        t, f = D2A.analyse(ss, U, Rrep)
        Ts.append(t); FLs.append(f)
    T, FL = D2A.add_words(pd.concat(Ts, ignore_index=True), pd.concat(FLs, ignore_index=True))
    for d in (T, FL):
        d['grid'] = d.family.str.split('@').str[1]
        d['family'] = d.family.str.split('@').str[0]
        d['group'] = d.group.str.split('@').str[0]
    CN = D2A.counts(T.assign(family=T.family + '@' + T.grid))
    CN['grid'] = CN.family.str.split('@').str[1]
    CN['family'] = CN.family.str.split('@').str[0]
    renamed(T).to_csv(out('cells.csv'), index=False)
    renamed(FL).to_csv(out('family_level.csv'), index=False)
    CN.to_csv(out('counts.csv'), index=False)
    # the families of Grid(0, 0) against the family table of the wide-grid run
    S = pd.read_csv(os.path.join(D2_DIR, 'family_level.csv'))
    for ss in SEEDS:
        for prep in PREPS:
            for fam in ('W-rbf', 'W-pool', 'DW-q'):
                a = FL[(FL.grid == 'k0j0') & (FL.seeds_set == ss) & (FL.prep == prep) & (FL.metric == 'f1') & (FL.family == fam)].iloc[0]
                b = S[(S.seeds_set == ss) & (S.prep == prep) & (S.metric == 'f1') & (S.family == fam)]
                if len(b):
                    b = b.iloc[0]
                    rc.append(dict(reference=f'family {fam} of the wide-grid run, {ss}, F1', prep=prep, mean_delta_this_run=a.mean_delta, mean_delta_stored=b.mean_delta,
                                   abs_diff_mean_delta=abs(a.mean_delta - b.mean_delta), verdict_this_run=a.verdict, verdict_stored=b.verdict))
    pd.DataFrame(rc).to_csv(out('repro_check.csv'), index=False)
    # readings (RUNBOOK section 5): the two families on every reported grid, beside the wide-grid run
    rd = []

    def num(r):
        return f'{r.mean_delta:+.4f} ({r.two_lo90:+.4f}, {r.two_hi90:+.4f}) p_holm {r.p_holm:.4f} {r.word}'

    for prep in PREPS:
        for metric in METRICS:
            f = FL[(FL.prep == prep) & (FL.metric == metric)].set_index(['grid', 'seeds_set', 'family'])
            s = S[(S.prep == prep) & (S.metric == metric)].set_index(['seeds_set', 'family'])
            w = {}
            for (k, j) in grids:
                t = tag(k, j)
                for fam in ('W-rbf', 'W-pool'):
                    a, b = f.loc[(t, 's0_9', fam)], f.loc[(t, 's10_19', fam)]
                    w[(t, fam)] = lead_word(a.word, b.word) if metric == 'f1' else (a.word if a.word == b.word else 'not settled (not replicated)')
                    rd.append(dict(prep=prep, metric=metric, role=('primary' if (prep == 'train_only' and metric == 'f1') else 'sensitivity'), grid=t,
                                   extended_grid=bool(t == ext), bandwidth_from=B_STAGE[k], C_up_to=C_STAGE[j], family=fam, seeds_0_9=num(a), seeds_10_19=num(b), word=w[(t, fam)],
                                   wide_grid_run_seeds_0_9=f"{s.loc[('s0_9', fam)].mean_delta:+.4f} ({s.loc[('s0_9', fam)].two_lo90:+.4f}, {s.loc[('s0_9', fam)].two_hi90:+.4f}) {s.loc[('s0_9', fam)].word}",
                                   wide_grid_run_seeds_10_19=f"{s.loc[('s10_19', fam)].mean_delta:+.4f} ({s.loc[('s10_19', fam)].two_lo90:+.4f}, {s.loc[('s10_19', fam)].two_hi90:+.4f}) {s.loc[('s10_19', fam)].word}"))
            for (k, j) in grids:
                t = tag(k, j)
                rd.append(dict(prep=prep, metric=metric, role=('primary' if (prep == 'train_only' and metric == 'f1') else 'sensitivity'), grid=t, extended_grid=bool(t == ext),
                               bandwidth_from=B_STAGE[k], C_up_to=C_STAGE[j], family='outcome', word=outcome(w[(t, 'W-rbf')], w[(t, 'W-pool')]) if metric == 'f1' else ''))
    RD = pd.DataFrame(rd)
    RD.to_csv(out('reading.csv'), index=False)
    # the selection repeated without candidates that had a stopped fit (unit aggregates)
    m = PK.merge(PKn, on=['prep', 'model', 'q', 'seed', 'grid'], suffixes=('', '_nostop'))
    m['changed'] = ~(np.isclose(m.C, m.C_nostop) & np.isclose(m.bw, m.bw_nostop))
    NS = m.assign(seeds_set=np.where(m.seed < 10, 's0_9', 's10_19')).groupby(['grid', 'prep', 'seeds_set']).agg(
        units=('changed', 'size'), picks_with_a_stopped_fit=('stopped_fit', 'sum'), picks_with_a_fit_at_the_cap=('capped_fit', 'sum'),
        picks_changed_without_stopped_candidates=('changed', 'sum'), mean_test_f1=('test_f1', 'mean'), mean_test_f1_without_stopped_candidates=('test_f1_nostop', 'mean')).reset_index()
    NS.to_csv(out('picks_without_stopped.csv'), index=False)
    # summary
    f4, fp = '{:+.4f}', '{:.4f}'
    L = ['# Extended quantum grid on the insurance cells (generated by analyze.py, aggregates only)', '',
         f'The extended grid is Grid(3, {J}): bandwidths from 2 down to 1/128, C up to {C_STAGE[J]:g}. Grid(k, j) = bandwidths down to 1/16 x 2^-k, C up to 10,000 x 10^j. '
         'Difference = first model minus second; interval = two-level patient-cluster bootstrap, 90 percent, 2,000 resamples.', '', '## Readings', '']
    L += D2A.md(RD, list(RD.columns))
    L += ['', '## Edge rule', '']
    L += D2A.md(E, ['grid', 'seeds_set', 'prep', 'axis', 'side', 'edge_value', 'next_value', 'picks_on_edge', 'share', 'mean_best_cv_f1_edge', 'mean_best_cv_f1_next', 'abs_difference', 'status'],
                {'share': '{:.3f}', 'mean_best_cv_f1_edge': '{:.5f}', 'mean_best_cv_f1_next': '{:.5f}', 'abs_difference': '{:.5f}'})
    L += ['', '## Families, F1', '']
    FLr = renamed(FL)
    L += D2A.md(FLr[FLr.metric == 'f1'], ['grid', 'seeds_set', 'prep', 'group', 'family', 'first', 'second', 'mean_first', 'mean_second', 'mean_delta', 'two_lo90', 'two_hi90', 'wins', 'losses',
                                          'p_signflip_two_sided', 'p_holm', 'verdict', 'word'],
                {'mean_first': fp, 'mean_second': fp, 'mean_delta': f4, 'two_lo90': f4, 'two_hi90': f4, 'p_signflip_two_sided': fp, 'p_holm': fp})
    with open(out('summary.md'), 'w') as fh:
        fh.write('\n'.join(L) + '\n')
    print(RD[RD.role == 'primary'][['grid', 'family', 'seeds_0_9', 'seeds_10_19', 'word', 'wide_grid_run_seeds_0_9', 'wide_grid_run_seeds_10_19']].to_string())
    print(pd.DataFrame(rc).to_string())
    print(NS.to_string())


if __name__ == '__main__':
    mode = sys.argv[1]
    T0 = time.time()
    D2A.T0 = T0
    os.makedirs(OUT, exist_ok=True)
    G, J = load_grid()
    print(f'{len(G)} grid rows, {G.groupby(["prep", "model", "q", "seed"]).ngroups} units and arms, further values of C fitted: {J}', flush=True)
    if mode == 'edges':
        edges(G, J)
    elif mode == 'analyze':
        analyze(G, J)
    else:
        sys.exit('unknown mode')
    print(f'analyze {mode} finished, {time.time() - T0:.0f}s')
