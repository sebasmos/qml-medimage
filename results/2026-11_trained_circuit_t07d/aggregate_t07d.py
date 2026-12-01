#!/usr/bin/env python
"""aggregate_t07d.py -- aggregators of T07d (RUNBOOK.md of this folder; the readings are applied mechanically).

  python aggregate_t07d.py stageA     # t07d_A_cells.csv, t07d_A_clustered.csv, t07d_A_validity.csv, t07d_A_artefact.csv, t07d_A_picks.csv, t07d_A_means.csv, t07d_A_summary.md
  python aggregate_t07d.py stageB     # t07d_B_cells.csv, t07d_B_clustered.csv, t07d_B_training.csv, t07d_B_curve.csv, t07d_B_picks.csv, t07d_B_means.csv, t07d_B_summary.md

Aggregates only. The per-row test scores are read from the private store on the cluster for the patient-clustered intervals; none is written here.
Class rule, Holm family, validity rule and clustered interval are those of T07c (imported from aggregate_r4.py of the hybrid-kernel folder)."""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
HK = os.path.join(RES, '2026-11_method_hybrid_kernels_pqk')
ROOT = os.environ.get('T07D_ROOT', HERE)
PRIV = os.environ.get('T07D_PRIV', '/orcd/pool/005/sebasmos/qml_t07d_private')
T7C_PARTS = os.environ.get('T07D_T7C_PARTS', os.path.join(RES, '2026-11_trained_circuit_t07c', 'parts_stage2'))     # the override is used by the smoke test only
ENC = ['medsiglip-448-v2', 'rad-dino']
QS = [4, 8, 12, 64]
KERNELS = ['fid', 'pqk']
SEEDS = [int(x) for x in os.environ.get('T07D_SEEDS', '0,1,2,3,4,5,6,7,8,9').split(',')]            # the override is used by the smoke test only
NORM_MIN, KTA_MIN = 0.5, 0.01          # movement threshold of T07b and T07c
ARTEFACT = 0.005                       # stage A: the q = 64 fidelity loss is a grid artefact if the mean is within this margin
CONV_MIN = 15                          # stage B: converged if the stop rule fired in at least this many of the 20 runs of a cell
LONG = {'fid': 'fidelity', 'pqk': 'projected'}
C_MIN, C_MAX, M_MIN, M_MAX = 0.03125, 1.0, 0.0625, 16.0

sys.path.insert(0, HK)
_cwd = os.getcwd()
import aggregate_r4 as A  # noqa: E402  (loads parts_b: stored rbf_cv, fid_cv, pqk_cv; changes into its folder)
os.chdir(_cwd)


def out(name):
    return os.path.join(ROOT, name)


def write(name, lines):
    t = '\n'.join(lines) + '\n'
    assert chr(0x2014) not in t
    with open(out(name), 'w') as f:
        f.write(t)
    print('wrote', out(name))


def load(stage):
    N = A.load(out(f'parts_stage{stage}'), 'D:', detail=True)
    if not len(N):
        return N
    return N[N.seed.isin(SEEDS) & N.q.isin(QS) & N.model.isin(ENC)].drop_duplicates(['model', 'q', 'seed', 'method'])


def tabs(W, names):
    """One table per contrast (a minus b), Holm over the 8 cells of that contrast (2 encoders x 4 q), as T07c."""
    ts = []
    for a, b in names:
        la, lb = a.replace('D:', ''), b.replace('D:', '')
        t = A.contrast_tab(W, {f'{la} minus {lb}': A.diff(a, b)}, {f'q{q}': [q] for q in QS})
        if len(t):
            ts.append(t)
    return pd.concat(ts, ignore_index=True) if ts else pd.DataFrame()


def add16(T, kinds):
    """Second family: Holm over the 16 cells of the two kernel types of one contrast kind (reported beside the T07c family, not used by the readings)."""
    T['p_holm16'] = np.nan
    T['cls16'] = ''
    for fa, fb in kinds:
        names = [f'{k}{fa} minus {fb if fb == "rbf_cv" else k + fb}' for k in KERNELS]
        m = T.contrast.isin(names) & T.p.notna()
        if not m.any():
            continue
        T.loc[m, 'p_holm16'] = A.holm(T.loc[m, 'p'].values)
        for i in T.index[m]:
            r = T.loc[i]
            T.loc[i, 'cls16'] = 'ahead' if (r['mean'] >= 0.002 and r.lo > 0 and r.p_holm16 < 0.05) else 'behind' if (r['mean'] <= -0.002 and r.hi < 0 and r.p_holm16 < 0.05) else 'tied'
    return T


def load_store():
    S = {}
    for f in glob.glob(os.path.join(PRIV, 'scores', '*.npz')):
        b = os.path.basename(f)[:-4]
        b = b[2:] if b[:2] in ('A_', 'B_') else b
        m, rest = b.split('_q')
        q, s = rest.split('_s')
        s = s.split('_')[0]
        if m in ENC and int(s) in SEEDS:
            z = dict(np.load(f, allow_pickle=True))
            d = S.setdefault((m, int(q), int(s)), {})
            if 'y' in d:
                assert np.array_equal(d['y'], z['y']) and np.array_equal(d['subject'], z['subject']), 'test rows differ between the stores of one run'
            d.update(z)
    return S


def cluster_diff(S, model, q, a, b, Rn=2000):
    """As aggregate_t07c.cluster_diff: test subjects resampled with replacement across the seeds of an encoder, 2000 resamples, generator seed 0,
    percentile interval of the mean over seeds of the weighted AUC difference. The 95 percent bounds are stored too."""
    keys = sorted(k for k in S if k[0] == model and k[1] == q and ('dec_' + a) in S[k] and ('dec_' + b) in S[k])
    if not keys:
        return None
    subj = sorted({x for k in keys for x in S[k]['subject']})
    idx = {x: i for i, x in enumerate(subj)}
    rng = np.random.RandomState(0)
    C = rng.multinomial(len(subj), np.ones(len(subj)) / len(subj), size=Rn).astype(np.float64)
    per, pts = [], []
    for k in keys:
        d = S[k]
        Wt = C[:, np.array([idx[x] for x in d['subject']])]
        per.append(A.wauc(d['y'], d['dec_' + a], Wt) - A.wauc(d['y'], d['dec_' + b], Wt))
        pts.append(A.auc_safe(d['y'], d['dec_' + a]) - A.auc_safe(d['y'], d['dec_' + b]))
    dist = np.mean(per, axis=0)
    return dict(n_seeds=len(keys), n_subjects=len(subj), mean=float(np.mean(pts)), lo90=float(np.percentile(dist, 5)), hi90=float(np.percentile(dist, 95)),
                lo95=float(np.percentile(dist, 2.5)), hi95=float(np.percentile(dist, 97.5)))


def clustered(S, ta, tb):
    CL = []
    for k in KERNELS:
        for q in QS:
            for m in ENC:
                r = cluster_diff(S, m, q, k + ta, k + tb)
                if r:
                    CL.append(dict(kernel=k, model=m, cell=f'q{q}', contrast=f'{k}{ta} minus {k}{tb}', **r, above0=bool(r['lo90'] > 0), below0=bool(r['hi90'] < 0),
                                   above0_95=bool(r['lo95'] > 0), below0_95=bool(r['hi95'] < 0)))
    return pd.DataFrame(CL)


def details(N, method):
    g = N[N.method == method]
    return [(r.model, r.q, r.seed, json.loads(r.detail)) for r in g.itertuples() if isinstance(r.detail, str) and r.detail]


def picks_table(N, methods):
    P = []
    for me in methods:
        for q in QS:
            ds = [d for (m, qq, s, d) in details(N, me) if qq == q]
            if not ds:
                continue
            n = len(ds)
            cs = [d['c'] for d in ds]
            row = dict(method=me.replace('D:', ''), q=q, runs=n, share_scale_smallest=sum(c == C_MIN for c in cs) / n, share_scale_largest=sum(c == C_MAX for c in cs) / n,
                       scale_counts=' '.join(f'{c:g}:{cs.count(c)}' for c in sorted(set(cs), reverse=True)))
            if 'mult' in ds[0]:
                ms = [d['mult'] for d in ds]
                row.update(share_mult_smallest=sum(x == M_MIN for x in ms) / n, share_mult_largest=sum(x == M_MAX for x in ms) / n, mult_counts=' '.join(f'{x:g}:{ms.count(x)}' for x in sorted(set(ms))),
                           share_any_edge=sum((d['c'] in (C_MIN, C_MAX)) or (d['mult'] in (M_MIN, M_MAX)) for d in ds) / n)
            else:
                row.update(share_any_edge=sum(c in (C_MIN, C_MAX) for c in cs) / n)
            P.append(row)
    # the stored RBF reference of the same runs: nine widths, 1/256 to 16 times the default
    Bd = A.load(os.path.join(HK, 'parts_b'), detail=True)
    Bd = Bd[(Bd.method == 'rbf_cv') & Bd.seed.isin(SEEDS) & Bd.model.isin(ENC)].drop_duplicates(['model', 'q', 'seed'])
    for q in QS:
        ks = []
        for x in Bd[Bd.q == q].detail:
            if isinstance(x, str) and x:
                d = json.loads(x)
                ks.append(max(d, key=d.get))
        if ks:
            n = len(ks)
            P.append(dict(method='rbf_cv (stored reference)', q=q, runs=n, share_scale_smallest=ks.count('rbf_g1/256') / n, share_scale_largest=ks.count('rbf_g16') / n,
                          scale_counts=' '.join(f'{k.replace("rbf_g", "")}:{ks.count(k)}' for k in sorted(set(ks))), share_any_edge=(ks.count('rbf_g1/256') + ks.count('rbf_g16')) / n))
    return pd.DataFrame(P)


def means_table(N, extra=()):
    M = N.groupby(['method', 'model', 'q']).agg(runs=('auc', 'size'), mean_auc=('auc', 'mean'), mean_cv_auc=('cv_auc', 'mean')).reset_index()
    M['method'] = M.method.str.replace('D:', '', regex=False)
    b = A.B[A.B.method.isin(['rbf_cv', 'fid_cv', 'pqk_cv']) & A.B.seed.isin(SEEDS) & A.B.q.isin(QS) & A.B.model.isin(ENC)].drop_duplicates(['model', 'q', 'seed', 'method'])
    Mb = b.groupby(['method', 'model', 'q']).agg(runs=('auc', 'size'), mean_auc=('auc', 'mean'), mean_cv_auc=('cv_auc', 'mean')).reset_index()
    return pd.concat([M, Mb] + list(extra), ignore_index=True)


def fmt_tab(T):
    L = ['| contrast | encoder | cell | n | mean | 95% interval | Holm p (8 cells) | class | Holm p (16 cells) | class (16) |', '|---|---|---|---|---|---|---|---|---|---|']
    for r in T.itertuples():
        h16 = f'{r.p_holm16:.4f}' if not np.isnan(r.p_holm16) else ''
        L.append(f'| {r.contrast} | {r.model} | {r.cell} | {r.n} | {r.mean:+.4f} | [{r.lo:+.4f}, {r.hi:+.4f}] | {r.p_holm:.4f} | {r.cls} | {h16} | {r.cls16} |')
    return L


def fmt_cl(CL):
    L = ['| contrast | encoder | cell | seeds | test subjects | mean | patient-clustered 90% | patient-clustered 95% | 90% excludes 0 |', '|---|---|---|---|---|---|---|---|---|']
    for r in CL.itertuples():
        L.append(f'| {r.contrast} | {r.model} | {r.cell} | {r.n_seeds} | {r.n_subjects} | {r.mean:+.4f} | [{r.lo90:+.4f}, {r.hi90:+.4f}] | [{r.lo95:+.4f}, {r.hi95:+.4f}] | {"above" if r.above0 else "below" if r.below0 else "no"} |')
    return L


def fmt_picks(P):
    L = ['| method | q | runs | smallest scale picked | largest scale picked | smallest multiplier | largest multiplier | any edge | scale counts | multiplier counts |', '|---|---|---|---|---|---|---|---|---|---|']
    for r in P.fillna('').itertuples():
        f = lambda x: f'{x:.2f}' if x != '' else ''
        L.append(f'| {r.method} | {r.q} | {r.runs} | {f(r.share_scale_smallest)} | {f(r.share_scale_largest)} | {f(getattr(r, "share_mult_smallest", ""))} | {f(getattr(r, "share_mult_largest", ""))} | {f(r.share_any_edge)} | {r.scale_counts} | {getattr(r, "mult_counts", "")} |')
    return L


def count_cls(T, cn_suffix):
    t = T[T.contrast.str.endswith(cn_suffix)]
    return {c: int((t.cls == c).sum()) for c in ('ahead', 'tied', 'behind', 'missing')}


# ----------------------------------------------------------------------------- stage A
def stageA():
    N = load('A')
    if not len(N):
        print('no stage-A parts'); return
    n, total = A.nruns(N), len(QS) * len(ENC) * len(SEEDS)
    W = A.wide(A.B, N)
    names = []
    for k in KERNELS:
        names += [(f'D:{k}T200w', f'D:{k}Uw'), (f'D:{k}T200w', 'rbf_cv'), (f'D:{k}T200w', f'{k}_cv'), (f'D:{k}Uw', 'rbf_cv'), (f'D:{k}T200w', f'D:{k}T200n'), (f'D:{k}Uw', f'D:{k}Un'),
                  (f'D:{k}T200n', f'D:{k}Un')]
    T = add16(tabs(W, names), [('T200w', 'Uw'), ('T200w', 'rbf_cv')])
    T.to_csv(out('t07d_A_cells.csv'), index=False)
    CL = clustered(load_store(), 'T200w', 'Uw')
    CL.to_csv(out('t07d_A_clustered.csv'), index=False)
    # validity: the narrow-grid replicas against the T07c rows of the same runs (amended rule of the hybrid-kernel RUNBOOK, as T07c)
    T7 = A.load(T7C_PARTS, '')
    V = []
    for label, arm, old in (('untrained controls on the T07c grid against T07c', 'Un', 'U'), ('trained (200 iterations) on the T07c grid against T07c', 'T200n', 'T')):
        new = N[N.method.isin([f'D:{k}{arm}' for k in KERNELS])].copy()
        new['method'] = new.method.str.replace('D:', '', regex=False).str.replace(arm, old, regex=False)
        v = A.validity(new, T7, [k + old for k in KERNELS]) if len(T7) else (float('nan'), float('nan'), 0)
        V.append(dict(check=label, mean_abs_auc_diff=v[0], max_abs_auc_diff=v[1], entries=v[2], valid=bool(v[2] and v[0] <= 1e-4 and v[1] <= 0.003)))
    V = pd.DataFrame(V)
    V.to_csv(out('t07d_A_validity.csv'), index=False)
    vok = bool(V.valid.all())
    P = picks_table(N, [f'D:{k}{arm}' for k in KERNELS for arm in ('T200w', 'Uw', 'T200n', 'Un')])
    P.to_csv(out('t07d_A_picks.csv'), index=False)
    means_table(N).to_csv(out('t07d_A_means.csv'), index=False)
    # the fixed rule of stage A for the fidelity kernel at q = 64
    AR = []
    for m in ENC:
        w = T[(T.contrast == 'fidT200w minus fidUw') & (T.model == m) & (T.cell == 'q64')]
        o = T[(T.contrast == 'fidT200n minus fidUn') & (T.model == m) & (T.cell == 'q64')]
        if len(w) and not np.isnan(w['mean'].iloc[0]):
            AR.append(dict(model=m, mean_narrow_grid=float(o['mean'].iloc[0]) if len(o) else np.nan, mean_wide_grid=float(w['mean'].iloc[0]), lo=float(w.lo.iloc[0]), hi=float(w.hi.iloc[0]),
                           p_holm=float(w.p_holm.iloc[0]), cls=w.cls.iloc[0], within_margin=bool(abs(w['mean'].iloc[0]) <= ARTEFACT)))
    AR = pd.DataFrame(AR)
    AR.to_csv(out('t07d_A_artefact.csv'), index=False)
    if len(AR) == len(ENC) and AR.within_margin.all():
        art = f'the q = 64 fidelity loss of T07c is a grid artefact (trained minus untrained within plus or minus {ARTEFACT} AUC for both encoders once both arms are tuned on the wider grid)'
    elif len(AR) == len(ENC) and not AR.within_margin.any():
        art = (f'the q = 64 fidelity loss of T07c is NOT a grid artefact (trained minus untrained stays outside plus or minus {ARTEFACT} AUC for both encoders on the wider grid; class: '
               + ', '.join(f'{r.model} {r.cls}' for r in AR.itertuples()) + ')')
    elif len(AR) == len(ENC):
        art = (f'mixed: the q = 64 fidelity loss is within plus or minus {ARTEFACT} AUC on the wider grid for ' + ', '.join(r.model for r in AR.itertuples() if r.within_margin)
               + ' and outside it for ' + ', '.join(r.model for r in AR.itertuples() if not r.within_margin))
    else:
        art = 'not decided (runs missing)'
    cu, cr = count_cls(T, 'T200w minus fidUw'), count_cls(T, 'T200w minus rbf_cv')
    cu2 = count_cls(T, 'T200w minus pqkUw')
    L = ['# T07d stage A: the stored T07c parameters (200 iterations) and the untrained control, both tuned on the wider grid (no training in this stage)', '',
         f'Runs: {n} of {total}{"" if n == total else " PARTIAL, not final"}. Wider grid: angle scales 1 to 1/32 (T07c: 1 to 1/8); projected-kernel gamma multipliers 1/16 to 16 (T07c: 1/4 to 4). '
         'Same folds, same test rows, same class rule and Holm family as T07c (8 cells per contrast); the Holm p over the 16 cells of both kernel types is given beside it. Aggregates only.', '',
         (f'**Stage A reading (rule of RUNBOOK.md): {art}.**' if vok else f'**No reading: the validity check fails (the narrow-grid replicas differ from T07c beyond the amended rule).** Mechanical outcome, for information only: {art}.'), '',
         f'Trained (200 iterations) minus untrained on the wider grid, 16 cells: fidelity {cu["ahead"]} ahead, {cu["tied"]} tied, {cu["behind"]} behind; projected {cu2["ahead"]} ahead, {cu2["tied"]} tied, {cu2["behind"]} behind. '
         f'Trained minus the CV-tuned RBF, 16 cells: {cr["ahead"]} ahead, {cr["tied"]} tied, {cr["behind"]} behind.', '']
    for r in V.itertuples():
        L.append(f'Validity, {r.check}: mean absolute AUC difference {r.mean_abs_auc_diff:.1e}, largest {r.max_abs_auc_diff:.4f} over {r.entries} entries ({"valid" if r.valid else "INVALID"}).')
    L += [''] + fmt_tab(T) + [''] + fmt_cl(CL) + ['', 'Tuning picks (share of runs at an edge of the grid; `n` rows are the T07c grid, `w` rows the wider grid; the RBF reference is the stored column of the same runs):', ''] + fmt_picks(P)
    write('t07d_A_summary.md', L)


# ----------------------------------------------------------------------------- stage B
def stageB():
    NA, NB = load('A'), load('B')
    if not len(NB) or not len(NA):
        print('stage-A or stage-B parts missing'); return
    have = NB.groupby(['model', 'q', 'seed']).method.nunique()
    n, total = int((have == len(KERNELS)).sum()), len(QS) * len(ENC) * len(SEEDS)
    N = pd.concat([NA, NB], ignore_index=True)
    W = A.wide(A.B, N)
    names = []
    for k in KERNELS:
        names += [(f'D:{k}T800w', f'D:{k}Uw'), (f'D:{k}T800w', 'rbf_cv'), (f'D:{k}T800w', f'D:{k}T200w'), (f'D:{k}T800w', f'{k}_cv')]
    T = add16(tabs(W, names), [('T800w', 'Uw'), ('T800w', 'rbf_cv')])
    T.to_csv(out('t07d_B_cells.csv'), index=False)
    CL = clustered(load_store(), 'T800w', 'Uw')
    CL.to_csv(out('t07d_B_clustered.csv'), index=False)
    TR = []
    for k in KERNELS:
        for q in QS:
            ds = [d for (m, qq, s, d) in details(NB, f'D:{k}T800w') if qq == q]
            if not ds:
                continue
            med = lambda f: float(np.median([f(d) for d in ds]))
            sub, hold = med(lambda d: d['kta_end'] - d['kta_start']), med(lambda d: d['hold_kept'] - d['hold_start'])
            sub2, hold2 = med(lambda d: d['kta_kept200'] - d['kta_start']), med(lambda d: d['hold_kept200'] - d['hold_start'])
            nf = sum(bool(d['fired']) for d in ds)
            norm = med(lambda d: d['norm'])
            TR.append(dict(kernel=k, q=q, runs=len(ds), stop_rule_fired=nf, converged=bool(nf >= CONV_MIN), median_iterations=med(lambda d: d['iters_run']), min_iterations=int(min(d['iters_run'] for d in ds)),
                           max_iterations=int(max(d['iters_run'] for d in ds)), median_kept_iter=med(lambda d: d['kept_iter']), median_norm=norm, median_norm_s=med(lambda d: d['norm_s']), median_norm_b=med(lambda d: d['norm_b']),
                           median_kta_start=med(lambda d: d['kta_start']), median_kta_gain=sub, median_kta_gain_200=sub2, median_hold_start=med(lambda d: d['hold_start']), median_hold_gain=hold, median_hold_gain_200=hold2,
                           transfer_ratio=hold / sub if sub > 0 else np.nan, transfer='transfers' if (sub > 0 and hold >= 0.5 * sub) else 'partly' if hold > 0 else 'does not transfer',
                           transfer_200='transfers' if (sub2 > 0 and hold2 >= 0.5 * sub2) else 'partly' if hold2 > 0 else 'does not transfer',
                           runs_hold_gain_positive=sum((d['hold_kept'] - d['hold_start']) > 0 for d in ds), mean_clipped_share=float(np.mean([d['nclip'] / d['iters_run'] for d in ds])),
                           moved=bool(norm >= NORM_MIN and sub >= KTA_MIN)))
    TR = pd.DataFrame(TR)
    TR.to_csv(out('t07d_B_training.csv'), index=False)
    fs = sorted(glob.glob(out('parts_stageB/curve_*.csv')))
    C = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    C = C[C.seed.isin(SEEDS) & C.model.isin(ENC)]
    st = C[C.k == 0].set_index(['model', 'q', 'seed', 'kernel'])[['kta_sub', 'kta_hold']]
    C = C.join(st, on=['model', 'q', 'seed', 'kernel'], rsuffix='_0')
    C['sub_gain'], C['hold_gain'] = C.kta_sub - C.kta_sub_0, C.kta_hold - C.kta_hold_0
    C.groupby(['kernel', 'q', 'k']).agg(runs=('sub_gain', 'size'), mean_sub_gain=('sub_gain', 'mean'), mean_hold_gain=('hold_gain', 'mean')).reset_index().to_csv(out('t07d_B_curve.csv'), index=False)
    P = picks_table(N, [f'D:{k}{arm}' for k in KERNELS for arm in ('T800w', 'T200w', 'Uw')])
    P.to_csv(out('t07d_B_picks.csv'), index=False)
    means_table(N).to_csv(out('t07d_B_means.csv'), index=False)
    va = pd.read_csv(out('t07d_A_validity.csv')) if os.path.exists(out('t07d_A_validity.csv')) else pd.DataFrame()
    vok = bool(len(va) and va.valid.all())

    def cls(cn, c):
        return set(map(tuple, T[(T.contrast == cn) & (T.cls == c)][['model', 'cell']].values))
    moved = {(r.kernel, f'q{r.q}') for r in TR.itertuples() if r.moved}
    conv = {(r.kernel, f'q{r.q}') for r in TR.itertuples() if r.converged}
    gains, helps, behind_rbf, hurts, tie_moved, tie_unmoved = [], [], [], [], [], []
    for k in KERNELS:
        tu, tr = cls(f'{k}T800w minus {k}Uw', 'ahead'), cls(f'{k}T800w minus rbf_cv', 'ahead')
        for (m, c) in sorted(tu & tr):
            ok = len(CL) and bool(CL[(CL.kernel == k) & (CL.model == m) & (CL.cell == c)].above0.all())
            gains.append(f'{LONG[k]} {m} {c}' + (' (patient-clustered interval above 0)' if ok else ' (NOT confirmed by the patient-clustered interval)'))
        helps += [f'{LONG[k]} {m} {c}' for (m, c) in sorted(tu - tr)]
        behind_rbf += [f'{LONG[k]} {m} {c}' for (m, c) in sorted(cls(f'{k}T800w minus rbf_cv', 'behind'))]
        hurts += [f'{LONG[k]} {m} {c}' for (m, c) in sorted(cls(f'{k}T800w minus {k}Uw', 'behind'))]
        for q in QS:
            (tie_moved if (k, f'q{q}') in moved else tie_unmoved).append(f'{LONG[k]} q{q}')
    if gains:
        outcome = 'the trained circuit gains (ahead of its untrained control and ahead of the tuned RBF after Holm) in: ' + '; '.join(gains)
    elif helps:
        outcome = 'training helps the circuit but not past the tuned RBF (trained ahead of untrained, not ahead of rbf_cv) in: ' + '; '.join(helps)
    elif tie_moved:
        outcome = 'the trained circuit moves and still ties (no cell ahead of the untrained control or of the tuned RBF after Holm); the negative result is stated for: ' + ', '.join(tie_moved)
    else:
        outcome = 'not trained enough to say (no gain, and the movement threshold is not met)'
    cu, cr = {k: count_cls(T, f'{k}T800w minus {k}Uw') for k in KERNELS}, {k: count_cls(T, f'{k}T800w minus rbf_cv') for k in KERNELS}
    tot = lambda c, x: sum(c[k][x] for k in KERNELS)
    L = ['# T07d stage B: the T07c training continued to at most 800 SPSA iterations with a stop rule, tuned on the wider grid', '',
         f'Runs: {n} of {total}{"" if n == total else " PARTIAL, not final"} (2 encoders x q 4, 8, 12, 64 x seeds 0 to 9; each run trains the fidelity and the projected circuit). Class rule and Holm family as T07c (8 cells per contrast); '
         'the Holm p over the 16 cells of both kernel types is given beside it. The untrained control is the wider-grid control of stage A (it does not depend on the training). Aggregates only.', '',
         (f'**Stage B reading (rule of RUNBOOK.md): {outcome}.**' if vok else f'**No reading: the validity check of stage A fails or is missing.** Mechanical outcome, for information only: {outcome}.'), '',
         f'Trained (stage B) minus untrained, 16 cells: {tot(cu, "ahead")} ahead, {tot(cu, "tied")} tied, {tot(cu, "behind")} behind. Trained minus the CV-tuned RBF, 16 cells: {tot(cr, "ahead")} ahead, {tot(cr, "tied")} tied, {tot(cr, "behind")} behind.', '',
         f'Converged by the rule (stop rule fired in at least {CONV_MIN} of 20 runs): {", ".join(f"{LONG[k]} {c}" for (k, c) in sorted(conv)) or "no cell"}. '
         f'Not converged: {", ".join(f"{LONG[r.kernel]} q{r.q} ({r.stop_rule_fired} of {r.runs})" for r in TR.itertuples() if not r.converged) or "no cell"}.', '']
    if tie_unmoved:
        L += [f'Cells that do not meet the movement threshold (bounded wording kept there): {", ".join(tie_unmoved)}.', '']
    if hurts:
        L += [f'Training lowers the test AUC (trained behind untrained) in: {"; ".join(hurts)}.', '']
    if behind_rbf:
        L += [f'Trained kernel behind the tuned RBF in: {"; ".join(behind_rbf)}.', '']
    L += fmt_tab(T) + [''] + fmt_cl(CL)
    L += ['', '| kernel | q | runs | stop rule fired | converged | iterations (median, min, max) | median kept iterate | median norm | median alignment gain, training subsample (at 200) | median alignment gain, held-out rows (at 200) | transfer ratio | transfer | runs with held-out gain above 0 | clipped share | moved |',
          '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in TR.itertuples():
        L.append(f'| {LONG[r.kernel]} | {r.q} | {r.runs} | {r.stop_rule_fired} | {"yes" if r.converged else "no"} | {r.median_iterations:.0f}, {r.min_iterations}, {r.max_iterations} | {r.median_kept_iter:.0f} | {r.median_norm:.3f} | '
                 f'{r.median_kta_gain:+.4f} ({r.median_kta_gain_200:+.4f}) | {r.median_hold_gain:+.4f} ({r.median_hold_gain_200:+.4f}) | {r.transfer_ratio:.2f} | {r.transfer} | {r.runs_hold_gain_positive} | {r.mean_clipped_share:.2f} | {"yes" if r.moved else "no"} |')
    L += ['', 'Tuning picks on the wider grid (share of runs at an edge of the grid; the RBF reference is the stored column of the same runs):', ''] + fmt_picks(P)
    write('t07d_B_summary.md', L)


if __name__ == '__main__':
    for w in sys.argv[1:] or ['stageA']:
        {'stageA': stageA, 'stageB': stageB}[w]()
