#!/usr/bin/env python
"""aggregate_r4b.py -- aggregators of round 4b (RUNBOOK rows L57b, T07b, O08b, D20b; readings applied mechanically).
  python aggregate_r4b.py [l57b t07b o08b d20b | all]
Writes <row>_cells.csv and <row>_summary.md. Aggregates only; the T07b scores store is read from the private directory on the cluster."""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import aggregate_r4 as A  # noqa: E402  (loads parts_b, changes into the results folder)

ENC = A.ENC
PRIV = os.path.expanduser('~/orcd/pool/data_private/r4_t07b')
CELLS_REG = A.CELLS_REG


def row_l57b():
    Nf, Na = A.load('parts_l57b', 'F:', detail=True), A.load('parts_l57', 'A:')
    n = A.nruns(Nf)
    W = A.wide(A.B, Nf, Na)
    cells = {f'q{q}': [q] for q in (4, 8, 12)}
    con = {'fid_ard(F1) minus rbf_ard(F1)': A.diff('F:fid_ard', 'F:rbf_ard'), 'pqk_ard(F1) minus rbf_ard(F1)': A.diff('F:pqk_ard', 'F:rbf_ard'),
           'fid_ard(F1) minus fid_cv': A.diff('F:fid_ard', 'fid_cv'), 'pqk_ard(F1) minus pqk_cv': A.diff('F:pqk_ard', 'pqk_cv'), 'rbf_ard(F1) minus rbf_cv': A.diff('F:rbf_ard', 'rbf_cv'),
           'fid_ard(KTA) minus rbf_ard(KTA)': A.diff('A:fid_ard', 'A:rbf_ard'), 'pqk_ard(KTA) minus rbf_ard(KTA)': A.diff('A:pqk_ard', 'A:rbf_ard')}
    T = A.contrast_tab(W, con, cells)
    T.to_csv('l57b_cells.csv', index=False)
    lift = T[T.contrast.isin(['fid_ard(F1) minus rbf_ard(F1)', 'pqk_ard(F1) minus rbf_ard(F1)']) & (T.cls == 'ahead')]
    off = []
    for m in ('F:fid_ard', 'F:pqk_ard', 'F:rbf_ard'):
        for q, g in Nf[Nf.method == m].groupby('q'):
            v = [json.loads(x).get('off', 0) for x in g.detail if isinstance(x, str) and x]
            off.append(f'{m[2:]} q={q}: {np.mean(v):.2f} of {q} switched off')
    L = A.header('L57b summary: per-feature bandwidth by coordinate search on the cross-validated F1 (reading of RUNBOOK row L57b)', n, 120)
    L += [f'**Reading: {"the F1 rule lifts the quantum kernel above the RBF" if len(lift) else "no lift"}** ({len(lift)} of 6 cells ahead for a quantum kernel against the RBF with the same rule).', '', 'Features switched off (mean count): ' + '; '.join(off), ''] + A.fmt_tab(T)
    A.write('.', 'l57b_summary.md', L)


def load_store(qs):
    S = {}
    for f in glob.glob(os.path.join(PRIV, '*.npz')):
        b = os.path.basename(f)[:-4]
        m, rest = b.split('_q')
        q, s = rest.split('_s')
        if int(q) in qs and m in ENC:
            S[(m, int(q), int(s))] = dict(np.load(f, allow_pickle=True))
    return S


def cluster_diff(S, model, qs, a, b, R=2000):
    keys = sorted(k for k in S if k[0] == model and k[1] in qs)
    seeds = sorted({k[2] for k in keys})
    subj = sorted({x for k in keys for x in S[k]['subject']})
    idx = {x: i for i, x in enumerate(subj)}
    rng = np.random.RandomState(0)
    C = rng.multinomial(len(subj), np.ones(len(subj)) / len(subj), size=R).astype(np.float64)
    per, pts = [], []
    for s in seeds:
        if not all((model, q, s) in S for q in qs):
            continue
        bd, pd_ = [], []
        for q in qs:
            d = S[(model, q, s)]
            Wt = C[:, np.array([idx[x] for x in d['subject']])]
            bd.append(A.wauc(d['y'], d['dec_' + a], Wt) - A.wauc(d['y'], d['dec_' + b], Wt))
            pd_.append(A.auc_safe(d['y'], d['dec_' + a]) - A.auc_safe(d['y'], d['dec_' + b]))
        per.append(np.mean(bd, axis=0)); pts.append(np.mean(pd_))
    if not per:
        return None
    dist = np.mean(per, axis=0)
    return dict(n_seeds=len(per), mean=float(np.mean(pts)), lo90=float(np.percentile(dist, 5)), hi90=float(np.percentile(dist, 95)))


def row_t07b():
    N = A.load('parts_t07b', 'T:', detail=True)
    n = A.nruns(N)
    rows = []
    for grp, qs in (('q64', [64]), ('q4_8_12', [4, 8, 12])):
        S = load_store(qs)
        for kt, (a, b) in (('fidelity', ('fidT', 'fidU')), ('projected', ('pqkT', 'pqkU'))):
            for m in ENC:
                r = cluster_diff(S, m, qs, a, b)
                if r:
                    rows.append(dict(group=grp, kernel=kt, model=m, **r, ok=bool(r['mean'] > 0.002 and r['lo90'] > 0)))
    T = pd.DataFrame(rows)
    T.to_csv('t07b_cells.csv', index=False)
    mv = []
    for key, meth in (('fid', 'T:fidT'), ('pqk', 'T:pqkT')):
        for grp, qs in (('q64', [64]), ('q4_8_12', [4, 8, 12])):
            g = N[(N.method == meth) & N.q.isin(qs)]
            ds = [json.loads(x) for x in g.detail if isinstance(x, str) and x]
            if ds:
                norm = float(np.median([d['norm'] for d in ds])); gain = float(np.median([d['kta_end'] - d['kta_start'] for d in ds]))
                mv.append(dict(kernel=key, group=grp, runs=len(ds), median_norm=norm, median_norm_s=float(np.median([d['norm_s'] for d in ds])), median_norm_b=float(np.median([d['norm_b'] for d in ds])),
                               median_max_abs=float(np.median([d['max_abs'] for d in ds])), median_kta_gain=gain, moved=bool(norm >= 0.5 and gain >= 0.01)))
    M = pd.DataFrame(mv)
    M.to_csv('t07b_movement.csv', index=False)
    primary = T[T.group == 'q64']
    better = [k for k, g in primary.groupby('kernel') if len(g) == 2 and g.ok.all()]
    moved64 = M[M.group == 'q64'].moved.all() if len(M[M.group == 'q64']) else False
    outcome = 'the trained circuit is better' if better else 'no effect'
    if not better and not moved64:
        outcome += ' (stated as: not trained enough to say, the movement reading fails)'
    L = A.header('T07b summary: trainable circuit at q = 64 (reduced design) with logged parameter movement (reading of RUNBOOK row T07b)', n, 40)
    L[2] = f'Runs: {n} of 40 (10 at q = 64, 30 at q = 4, 8, 12){"" if n == 40 else " PARTIAL, not final"}. Intervals: patient-clustered 90 percent (test subjects resampled across the 5 seeds of an encoder, 2000 resamples).'
    L += [f'**Reading: {outcome}** (primary: q = 64, kernel types with both encoders above 0.002 and a clustered 90 percent interval above 0: {", ".join(better) if better else "none"}). **Movement: the training {"moved" if moved64 else "did not move"} the circuit at q = 64** by the fixed reading (median norm at least 0.5 and median alignment gain at least 0.01).', '',
          '| group | kernel | encoder | seeds | mean trained minus untrained | clustered 90% | counts |', '|---|---|---|---|---|---|---|']
    for r in T.itertuples():
        L.append(f'| {r.group} | {r.kernel} | {r.model} | {r.n_seeds} | {r.mean:+.4f} | [{r.lo90:+.4f}, {r.hi90:+.4f}] | {"yes" if r.ok else "no"} |')
    L += ['', '| kernel | group | runs | median norm of trained minus initial | scale part | offset part | median largest entry | median alignment gain | moved |', '|---|---|---|---|---|---|---|---|---|']
    for r in M.itertuples():
        L.append(f'| {r.kernel} | {r.group} | {r.runs} | {r.median_norm:.3f} | {r.median_norm_s:.3f} | {r.median_norm_b:.3f} | {r.median_max_abs:.3f} | {r.median_kta_gain:+.4f} | {"yes" if r.moved else "no"} |')
    # agreement with T07 at q <= 12 under the amended validity rule
    T7 = A.load('parts_t07', 'T:')
    a = N[N.q <= 12].drop_duplicates(['model', 'q', 'seed', 'method'])
    b = T7[T7.method.isin(['T:fidT', 'T:fidU', 'T:pqkT', 'T:pqkU'])].drop_duplicates(['model', 'q', 'seed', 'method'])
    mm = a.merge(b, on=['model', 'q', 'seed', 'method'], suffixes=('', '_t07'))
    if len(mm):
        d = (mm.auc - mm.auc_t07).abs()
        L += ['', f'Agreement with T07 at q = 4, 8, 12 (same seeds): mean absolute AUC difference {d.mean():.1e}, largest {d.max():.4f} over {len(mm)} entries ({"valid" if d.mean() <= 1e-4 and d.max() <= 0.003 else "INVALID by the amended rule"}).']
    A.write('.', 't07b_summary.md', L)


def row_o08b():
    N = A.load('parts_o08b', 'O:')
    n = A.nruns(N)
    W = A.wide(A.B, N)
    cells = {f'q{q}': [q] for q in (64, 128)}
    con = {'pqk3_cv minus pqk1_cv': A.diff('O:pqk3_cv', 'O:pqk1_cv'), 'pqkR_cv minus pqk1_cv': A.diff('O:pqkR_cv', 'O:pqk1_cv'), 'pqk3_cv minus rbf_cv': A.diff('O:pqk3_cv', 'rbf_cv'),
           'pqkR_cv minus rbf_cv': A.diff('O:pqkR_cv', 'rbf_cv'), 'pqk1_cv minus rbf_cv': A.diff('O:pqk1_cv', 'rbf_cv')}
    T = A.contrast_tab(W, con, cells)
    T.to_csv('o08b_cells.csv', index=False)
    gap = T[T.contrast.isin(['pqk3_cv minus rbf_cv', 'pqkR_cv minus rbf_cv']) & (T.cls == 'ahead')]
    q_only = T[T.contrast.isin(['pqk3_cv minus pqk1_cv', 'pqkR_cv minus pqk1_cv']) & (T.cls == 'ahead')]
    outcome = 'richer observables open a gap' if len(gap) else ('they help the quantum kernel only' if len(q_only) else 'no effect')
    # control check: pqk1_cv of this run against the stored pqk_cv of parts_b (same construction)
    chk = N[N.method == 'O:pqk1_cv'].assign(method='pqk_cv').merge(A.B[A.B.method == 'pqk_cv'], on=['model', 'q', 'seed', 'method'], suffixes=('', '_b'))
    cm = float((chk.auc - chk.auc_b).abs().mean()) if len(chk) else float('nan')
    L = A.header('O08b summary: richer projected-kernel observables at q = 64 and 128 (reading of RUNBOOK row O08b)', n, 80)
    L += [f'**Reading: {outcome}.** Control: the one-qubit kernel of this driver against the stored `pqk_cv` of the same runs, mean absolute AUC difference {cm:.1e} over {len(chk)} runs.', ''] + A.fmt_tab(T)
    A.write('.', 'o08b_summary.md', L)


def row_d20b():
    N = A.load('parts_scores', '')
    cells = dict(CELLS_REG)
    T = A.compare_hc6(N, 'scores', '', cells, '', 240)
    noise = float(T.change.abs().max())
    D = pd.read_csv('d20_cells.csv')
    D = D[D.cell.isin(CELLS_REG) & ((D.change.abs() > 0.002) | D.flip)]
    label = 'within rerun noise' if noise >= 0.002 else 'confirmed above rerun noise'
    T.to_csv('d20b_noise.csv', index=False)
    L = ['# D20b summary: re-check of D20 against run-level noise (reading of RUNBOOK row D20b)', '', f'Noise floor N: largest absolute change of the 24 HC6 regime cell means between two code-identical runs (scores store against parts_b, {A.nruns(N)} runs): {noise:.4f}.', '',
         f'**Reading: the written D20 outcome (material) is unchanged and is annotated: {label}.**', '', '| arm | contrast | encoder | cell | D20 change | change / N |', '|---|---|---|---|---|---|']
    for r in D.itertuples():
        L.append(f'| {r.arm} | {r.contrast} | {r.model} | {r.cell} | {r.change:+.4f} | {abs(r.change) / noise:.2f} |')
    A.write('.', 'd20b_summary.md', L)


ROWS = dict(l57b=row_l57b, t07b=row_t07b, o08b=row_o08b, d20b=row_d20b)
if __name__ == '__main__':
    want = [x for x in sys.argv[1:] if x != 'all'] or list(ROWS)
    for w in want:
        try:
            ROWS[w]()
            print('wrote', w)
        except Exception as e:
            print('FAILED', w, repr(e))
