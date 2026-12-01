#!/usr/bin/env python
"""aggregate_r4.py -- aggregators of round 4 (RUNBOOK rows L55 to X03, readings applied mechanically).
  python aggregate_r4.py ROW [ROW ...]    ROW in l55 l56 l57 k09 t07 o08 w27 scores(s18, c13, e17) d20 p23 m22b x03 all
Writes <row>_cells.csv and <row>_summary.md. Aggregates only (no per-patient values; PhysioNet DUA); the scores store is read from the private directory on the cluster."""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats as sst

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)
from agg_common import ENC, holm, write  # noqa: E402

PRIVATE = os.path.expanduser('~/orcd/pool/data_private/r4_scores')
SMALL, LARGE = [4, 8, 12], [64, 128, 256]
HC6 = [('HB_cv_select', 'bar_cvsel'), ('HB_cv_select', 'C7t_cv_select'), ('HB_alignf', 'C7t_alignf'), ('HB_cka_select', 'C7t_cka_select'), ('pqk_cv', 'rbf_cv'), ('fid_cv', 'rbf_cv')]


# ----------------------------------------------------------------------------- loading
def load(d, prefix='', full=True, detail=False):
    fs = sorted(glob.glob(os.path.join(d, 'res_*.csv')))
    if not fs:
        return pd.DataFrame()
    cols = ['model', 'q', 'seed', 'label', 'planted', 'ntrain', 'method', 'auc', 'cv_auc'] + (['detail'] if detail else [])
    r = pd.concat([pd.read_csv(f, usecols=lambda c: c in cols) for f in fs], ignore_index=True)
    r['planted'] = r.planted.astype(str)
    r = r[(r.planted == 'none') & (r.label == 'insurance')]
    if full:
        r = r[r.ntrain > 1000]
    if prefix:
        r['method'] = prefix + r.method
    return r


def wide(*dfs):
    W = None
    for d in dfs:
        if d is None or len(d) == 0:
            continue
        P = d.drop_duplicates(['model', 'q', 'seed', 'method']).pivot(index=['model', 'q', 'seed'], columns='method', values='auc')
        W = P if W is None else W.join(P, how='inner', rsuffix='_dup')
    return W


def cell_series(S, model, qs):
    """per-seed value of a (model, q, seed)-indexed series averaged over the q of the cell; a seed counts only if every q is present."""
    if S is None:
        return pd.Series(dtype=float)
    s = S.xs(model, level='model') if model in S.index.get_level_values('model') else pd.Series(dtype=float)
    s = s[s.index.get_level_values('q').isin(qs)].dropna()
    if len(s) == 0:
        return pd.Series(dtype=float)
    g = s.groupby(level='seed')
    ok = g.size() == len(qs)
    return g.mean()[ok]


def sc_stats(d, margin=0.002):
    d = np.asarray(d, float)
    n = len(d)
    if n < 3:
        return dict(n=n, mean=np.nan, lo=np.nan, hi=np.nan, p=np.nan)
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(n)
    t = sst.t.ppf(0.975, n - 1)
    return dict(n=n, mean=float(m), lo=float(m - t * se), hi=float(m + t * se), p=float(2 * sst.t.sf(abs(m) / se, n - 1)) if se > 0 else 1.0)


def classify(tab):
    """Standard class SC over the cells of ONE contrast: ahead if mean >= +0.002, 95 percent lower bound > 0 and Holm p < 0.05; behind mirror."""
    tab = tab.copy()
    ok = tab['p'].notna()
    tab['p_holm'] = np.nan
    if ok.any():
        tab.loc[ok, 'p_holm'] = holm(tab.loc[ok, 'p'].values)
    cls = []
    for r in tab.itertuples():
        if np.isnan(r.mean):
            cls.append('missing')
        elif r.mean >= 0.002 and r.lo > 0 and r.p_holm < 0.05:
            cls.append('ahead')
        elif r.mean <= -0.002 and r.hi < 0 and r.p_holm < 0.05:
            cls.append('behind')
        else:
            cls.append('tied')
    tab['cls'] = cls
    return tab


def contrast_tab(W, contrasts, cells, models=ENC):
    """contrasts: {name: f(W) -> Series indexed (model, q, seed)}; cells: {cell: qs}. Returns a table, one row per (contrast, model, cell), classified per (contrast, model-set)."""
    out = []
    for cn, f in contrasts.items():
        try:
            S = f(W)
        except KeyError:
            continue
        rows = []
        for m in models:
            for cl, qs in cells.items():
                d = cell_series(S, m, qs)
                rows.append(dict(contrast=cn, model=m, cell=cl, **sc_stats(d)))
        out.append(classify(pd.DataFrame(rows)))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def fmt_tab(T):
    L = ['| contrast | encoder | cell | n | mean | 95% interval | class |', '|---|---|---|---|---|---|---|']
    for r in T.itertuples():
        L.append(f'| {r.contrast} | {r.model} | {r.cell} | {r.n} | {r.mean:+.4f} | [{r.lo:+.4f}, {r.hi:+.4f}] | {r.cls} |')
    return L


def diff(a, b):
    return lambda W: W[a] - W[b]


def hc6_funcs(pre=''):
    return {f'{a} minus {b}': diff(pre + a, pre + b) for a, b in HC6}


def validity(new, old, methods):
    """Amended validity rule (7 Nov 2026, RUNBOOK): mean absolute AUC difference of the unchanged columns against parts_b at most 1e-4 and the largest at most 0.003 (platform noise of reruns of the same code is 3e-5 on average)."""
    a = new[new.method.isin(methods)].drop_duplicates(['model', 'q', 'seed', 'method'])
    b = old[old.method.isin(methods)].drop_duplicates(['model', 'q', 'seed', 'method'])
    m = a.merge(b, on=['model', 'q', 'seed', 'method'], suffixes=('', '_old'))
    d = (m.auc - m.auc_old).abs()
    return (float(d.mean()), float(d.max()), len(m)) if len(m) else (float('nan'), float('nan'), 0)


def vtext(v):
    mean, mx, n = v
    ok = bool(n and mean <= 1e-4 and mx <= 0.003)
    return ok, f'Validity (unchanged columns against parts_b, amended rule): mean absolute AUC difference {mean:.1e}, largest {mx:.4f} over {n} entries ({"valid" if ok else "INVALID, no reading"}).'


def nruns(d):
    return len(d.drop_duplicates(['model', 'q', 'seed'])) if len(d) else 0


def header(title, n, total):
    return [f'# {title}', '', f'Runs: {n} of {total}{"" if n == total else " PARTIAL, not final"}. Mean AUC differences over the 20 seeds (mean over the q of the cell); SC = ahead if mean >= +0.002, 95 percent interval above 0 and Holm p < 0.05 over the cells of that contrast (aggregates only).', '']


B = load('parts_b')
CELLS_REG = {'small(4,8,12)': SMALL, 'large(64,128,256)': LARGE}


# ----------------------------------------------------------------------------- rows
def row_l55():
    N = load('parts_l55', 'N:', detail=True)
    n = nruns(N)
    W = wide(B, N)
    cells = {'small(4,8,12)': SMALL, 'q64': [64]}
    con = {'HB_mkl minus C7t_mkl': diff('N:HB_alignf', 'N:C7t_alignf'), 'HB_mkl minus rbf_cv': diff('N:HB_alignf', 'rbf_cv'), 'H7_mkl minus C7_mkl': diff('N:H7_alignf', 'N:C7_alignf'),
           'C7t_mkl minus rbf_cv': diff('N:C7t_alignf', 'rbf_cv'), 'HB_mkl minus HB_alignf(NNLS, parts_b)': diff('N:HB_alignf', 'HB_alignf')}
    T = contrast_tab(W, con, cells)
    T.to_csv('l55_cells.csv', index=False)
    vok, vline = vtext(validity(N.assign(method=N.method.str[2:]), B, ['rbf_cv', 'pqk_cv', 'fid_cv', 'HB_cv_select', 'C7t_cv_select']))
    i = T[T.contrast == 'HB_mkl minus C7t_mkl'].set_index(['model', 'cell']).cls
    j = T[T.contrast == 'HB_mkl minus rbf_cv'].set_index(['model', 'cell']).cls
    gain = [k for k in i.index if i[k] == 'ahead' and j.get(k) == 'ahead']
    mat = [k for k in i.index if i[k] == 'ahead']
    outcome = 'hybrid gain' if gain else ('matched-classical gain only' if mat else 'no learned-weight gain')
    qs = []
    for r in N[N.method == 'N:HB_alignf'].itertuples():
        try:
            d = json.loads(r.detail) if isinstance(r.detail, str) and r.detail else {}
        except Exception:
            d = {}
        tot = sum(d.values()) or 1.0
        qs.append(sum(v for k, v in d.items() if k.startswith(('fid', 'pqk'))) / tot)
    L = header('L55 summary: fully learned multiple-kernel weights (reading of RUNBOOK row L55)', n, 160)
    L += [vline, '',
          f'**Reading: {outcome}.** Mean share of the learned weight on quantum members of HB (weights above 0.02 listed in the stored detail): {np.mean(qs) if qs else float("nan"):.3f}.', ''] + fmt_tab(T)
    write('.', 'l55_summary.md', L)


def row_l56():
    parts = {'pls': load('parts_l56_pls', 'pls:'), 'lda': load('parts_l56_lda', 'lda:')}
    cells = {'small(4,8,12)': SMALL, 'q64': [64], 'q128': [128]}
    Tall, L = [], []
    n = sum(nruns(v) for v in parts.values())
    L = header('L56 summary: supervised projections instead of PCA (reading of RUNBOOK row L56)', n, 400)
    outs = {}
    for v, N in parts.items():
        W = wide(B, N)
        if W is None:
            continue
        con = {}
        for x in ('rbf_cv', 'pqk_cv', 'fid_cv', 'HB_alignf', 'C7t_alignf'):
            con[f'D[{x}] {v} minus PCA'] = diff(f'{v}:{x}', x)
        con['D[pqk_cv] minus D[rbf_cv]'] = lambda W, v=v: (W[f'{v}:pqk_cv'] - W['pqk_cv']) - (W[f'{v}:rbf_cv'] - W['rbf_cv'])
        con['D[fid_cv] minus D[rbf_cv]'] = lambda W, v=v: (W[f'{v}:fid_cv'] - W['fid_cv']) - (W[f'{v}:rbf_cv'] - W['rbf_cv'])
        con[f'gap {v}: pqk_cv minus rbf_cv'] = diff(f'{v}:pqk_cv', f'{v}:rbf_cv')
        con[f'gap {v}: fid_cv minus rbf_cv'] = diff(f'{v}:fid_cv', f'{v}:rbf_cv')
        con[f'gap {v}: HB_alignf minus C7t_alignf'] = diff(f'{v}:HB_alignf', f'{v}:C7t_alignf')
        T = contrast_tab(W, con, cells)
        T['variant'] = v
        Tall.append(T)
        g = T[T.contrast.str.startswith('gap') & (T.cls == 'ahead')]
        qb = T[T.contrast.str.startswith('D[') & T.contrast.str.contains('minus D') & (T.cls == 'ahead')]
        bar = T[(T.contrast == f'D[rbf_cv] {v} minus PCA') & (T.cls == 'ahead')]
        outs[v] = 'quantum gap opens' if len(g) else ('bar rises' if len(bar) else 'no change')
        L += [f'## variant {v}: **{outs[v]}**; quantum benefits more in {len(qb)} cells', ''] + fmt_tab(T) + ['']
    if Tall:
        pd.concat(Tall).to_csv('l56_cells.csv', index=False)
    write('.', 'l56_summary.md', L)


def row_l57():
    N = load('parts_l57', 'A:', detail=True)
    n = nruns(N)
    W = wide(B, N)
    cells = {f'q{q}': [q] for q in (4, 8, 12)}
    con = {'fid_ard minus fid_cv': diff('A:fid_ard', 'fid_cv'), 'pqk_ard minus pqk_cv': diff('A:pqk_ard', 'pqk_cv'), 'rbf_ard minus rbf_cv': diff('A:rbf_ard', 'rbf_cv'),
           'fid_ard minus rbf_ard': diff('A:fid_ard', 'A:rbf_ard'), 'pqk_ard minus rbf_ard': diff('A:pqk_ard', 'A:rbf_ard')}
    T = contrast_tab(W, con, cells)
    T.to_csv('l57_cells.csv', index=False)
    lift = T[T.contrast.isin(['fid_ard minus rbf_ard', 'pqk_ard minus rbf_ard']) & (T.cls == 'ahead')]
    off = []
    for m in ('A:fid_ard', 'A:pqk_ard', 'A:rbf_ard'):
        for q, g in N[N.method == m].groupby('q'):
            v = [json.loads(x).get('off', 0) for x in g.detail if isinstance(x, str) and x]
            off.append(f'{m[2:]} q={q}: {np.mean(v):.2f} of {q} switched off')
    L = header('L57 summary: per-feature bandwidth by kernel-target alignment (reading of RUNBOOK row L57)', n, 120)
    L += [f'**Reading: {"ARD lifts the quantum kernel above the RBF" if len(lift) else "no lift"}** ({len(lift)} of 6 cells ahead for a quantum kernel against rbf_ard).', '', 'Features switched off (mean count): ' + '; '.join(off), ''] + fmt_tab(T)
    write('.', 'l57_summary.md', L)


def row_k09():
    N = load('parts_k09', '')
    n = nruns(N)
    W = wide(N)
    cells = {'small(8,12)': [8, 12], 'q64': [64], 'q256': [256]}
    con = {f'{a} minus bar2_cvsel': diff(a, 'bar2_cvsel') for a in ('pqk_cv', 'fid_cv', 'HB_alignf', 'krr_pqk_cv', 'krr_fid_cv')}
    con['krr_rbf_cv minus rbf_cv'] = diff('krr_rbf_cv', 'rbf_cv')
    con['xgb_big minus gb'] = diff('xgb_big', 'gb')
    con['bar2_cvsel minus bar_cvsel'] = diff('bar2_cvsel', 'bar_cvsel')
    T = contrast_tab(W, con, cells)
    T.to_csv('k09_cells.csv', index=False)
    vok, vline = vtext(validity(N, B, ['rbf_cv', 'pqk_cv', 'fid_cv', 'HB_alignf']))
    beat = T[T.contrast.str.endswith('bar2_cvsel') & ~T.contrast.str.startswith('bar2') & (T.cls == 'ahead')]
    L = header('K09 summary: more learners (reading of RUNBOOK row K09)', n, 160)
    L += [vline + ' bar_cvsel, gb, rf and lr are excluded (tree-model splits flip with last-bit changes; reruns of the same code differ by up to 0.03 AUC per run there).', '',
          f'**Reading: {"a quantum or hybrid method beats the enlarged bar" if len(beat) else "the classical bar holds"}** ({len(beat)} cells ahead).', ''] + fmt_tab(T)
    write('.', 'k09_summary.md', L)


def row_t07():
    N = load('parts_t07', 'T:')
    n = nruns(N)
    W = wide(B, N)
    cells = {f'q{q}': [q] for q in (4, 8, 12)}
    con = {'pqkT minus pqkU': diff('T:pqkT', 'T:pqkU'), 'fidT minus fidU': diff('T:fidT', 'T:fidU'), 'pqkT minus pqkR': diff('T:pqkT', 'T:pqkR'), 'fidT minus fidR': diff('T:fidT', 'T:fidR'),
           'pqkT minus rbf_cv': diff('T:pqkT', 'rbf_cv'), 'fidT minus rbf_cv': diff('T:fidT', 'rbf_cv'), 'pqkT minus pqk_cv': diff('T:pqkT', 'pqk_cv'), 'fidT minus fid_cv': diff('T:fidT', 'fid_cv')}
    T = contrast_tab(W, con, cells)
    T.to_csv('t07_cells.csv', index=False)
    def a(c):
        return set(map(tuple, T[(T.contrast == c) & (T.cls == 'ahead')][['model', 'cell']].values))
    both = (a('pqkT minus pqkU') & a('pqkT minus rbf_cv')) | (a('fidT minus fidU') & a('fidT minus rbf_cv'))
    tr = a('pqkT minus pqkU') | a('fidT minus fidU')
    outcome = 'trainable circuit adds something' if both else ('training helps the circuit but not past the RBF' if tr else 'no effect')
    L = header('T07 summary: trainable circuit (reading of RUNBOOK row T07; q = 64 variant see the amendment in RUNBOOK)', n, 120)
    L += [f'**Reading: {outcome}.**', ''] + fmt_tab(T)
    write('.', 't07_summary.md', L)


def row_o08():
    N = load('parts_o08', 'O:')
    n = nruns(N)
    W = wide(B, N)
    cells = {f'q{q}': [q] for q in (4, 8, 12)}
    con = {'pqk3_cv minus pqk1_cv': diff('O:pqk3_cv', 'O:pqk1_cv'), 'pqkR_cv minus pqk1_cv': diff('O:pqkR_cv', 'O:pqk1_cv'), 'pqk3_cv minus rbf_cv': diff('O:pqk3_cv', 'rbf_cv'),
           'pqkR_cv minus rbf_cv': diff('O:pqkR_cv', 'rbf_cv'), 'pqk1_cv minus rbf_cv': diff('O:pqk1_cv', 'rbf_cv')}
    T = contrast_tab(W, con, cells)
    T.to_csv('o08_cells.csv', index=False)
    gap = T[T.contrast.isin(['pqk3_cv minus rbf_cv', 'pqkR_cv minus rbf_cv']) & (T.cls == 'ahead')]
    q_only = T[T.contrast.isin(['pqk3_cv minus pqk1_cv', 'pqkR_cv minus pqk1_cv']) & (T.cls == 'ahead')]
    outcome = 'richer observables open a gap' if len(gap) else ('they help the quantum kernel only' if len(q_only) else 'no effect')
    L = header('O08 summary: richer projected-kernel observables (reading of RUNBOOK row O08)', n, 120)
    L += [f'**Reading: {outcome}.**', ''] + fmt_tab(T)
    write('.', 'o08_summary.md', L)


def row_w27():
    fs = sorted(glob.glob('parts_w27/x27_*.csv'))
    X = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()
    N = load('parts_w27', 'W:')
    n = nruns(N)
    C = X.groupby(['model', 'q']).agg(seeds=('seed', 'nunique'), align=('align', 'mean'), spearman=('spearman', 'mean'),
                                      pqk_end=('pqk_beta', lambda s: float(((s <= 1 / 64 + 1e-9) | (s >= 4 - 1e-9)).mean())), fid_end=('fid_beta', lambda s: float(((s <= 1 / 64 + 1e-9) | (s >= 4 - 1e-9)).mean())),
                                      pqk_small=('pqk_beta', lambda s: float((s <= 0.25 + 1e-9).mean()))).reset_index()
    C['cls'] = ['near-equivalent' if (r.align >= 0.95 and r.spearman >= 0.95) else 'distinct' if (r.align < 0.8 or r.spearman < 0.8) else 'intermediate' for r in C.itertuples()]
    C['pqk_at_end'] = C.pqk_end >= 0.5
    C['fid_at_end'] = C.fid_end >= 0.5
    C.to_csv('w27_cells.csv', index=False)
    W = wide(B, N)
    cells = {f'q{q}': [q] for q in (4, 8, 12, 64, 128, 256)}
    con = {'pqk_cv(wide) minus rbf_cv': diff('W:pqk_cv', 'rbf_cv'), 'fid_cv(wide) minus rbf_cv': diff('W:fid_cv', 'rbf_cv'), 'pqk_cv(wide) minus pqk_cv(parts_b)': diff('W:pqk_cv', 'pqk_cv'), 'fid_cv(wide) minus fid_cv(parts_b)': diff('W:fid_cv', 'fid_cv')}
    T = contrast_tab(W, con, cells)
    T.to_csv('w27_contrasts.csv', index=False)
    ndist = int((C.cls == 'distinct').sum())
    ahead = T[T.contrast.isin(['pqk_cv(wide) minus rbf_cv', 'fid_cv(wide) minus rbf_cv']) & (T.cls == 'ahead')]
    moved = T[T.contrast.str.contains('parts_b') & (T['mean'].abs() > 0.002)]
    if ndist > 2 or len(ahead):
        outcome = 'the tuned quantum kernels leave the near-classical regime'
    elif (C.cls == 'near-equivalent').any() or len(moved):
        outcome = 'the near-classical statement does not stand as written (a cell is near-equivalent or a contrast moved by more than 0.002)'
    else:
        outcome = 'the near-classical statement stands'
    bind = ('; the grid still binds (a lower bound) for ' + ', '.join(f'{r.model} q={r.q}' for r in C.itertuples() if r.pqk_at_end or r.fid_at_end)) if (C.pqk_at_end | C.fid_at_end).any() else ''
    L = header('W27 summary: widened angle-scale grid (reading of RUNBOOK row W27)', n, 240)
    L += [f'**Reading: {outcome}{bind}.** Cells by class: ' + ', '.join(f'{k} {int((C.cls == k).sum())}' for k in ('near-equivalent', 'intermediate', 'distinct')) + f' (B27a had 0 near-equivalent, 10 intermediate, 2 distinct).', '',
          '| encoder | q | seeds | alignment | Spearman | class | pqk_cv share at an end | fid_cv share at an end |', '|---|---|---|---|---|---|---|---|']
    for r in C.itertuples():
        L.append(f'| {r.model} | {r.q} | {r.seeds} | {r.align:.3f} | {r.spearman:.3f} | {r.cls} | {r.pqk_end:.2f} | {r.fid_end:.2f} |')
    L += [''] + fmt_tab(T)
    write('.', 'w27_summary.md', L)


def hc_cell_means(W, pre, cells):
    out = {}
    for a, b in HC6:
        if f'{pre}{a}' not in W or f'{pre}{b}' not in W:
            continue
        S = W[f'{pre}{a}'] - W[f'{pre}{b}']
        for m in ENC:
            for cl, qs in cells.items():
                d = cell_series(S, m, qs)
                if len(d):
                    out[(f'{a} minus {b}', m, cl)] = float(d.mean())
    return out


def compare_hc6(N, tag, pre, cells, title, total):
    """HC6 cell means of a rerun against parts_b: change and sign flip."""
    Wn = wide(N)
    Wb = wide(B)
    rows = []
    nm = hc_cell_means(Wn, '', cells)
    bm_ = hc_cell_means(Wb, '', cells)
    for k, v in nm.items():
        b = bm_.get(k, np.nan)
        rows.append(dict(contrast=k[0], model=k[1], cell=k[2], new=v, old=b, change=v - b, flip=bool(np.sign(v) != np.sign(b) and abs(v - b) > 0.001 and (abs(v) > 0.001 or abs(b) > 0.001))))
    T = pd.DataFrame(rows)
    return T


def row_regime(mode, tag, title, total, margin):
    N = load(f'parts_{mode}', '')
    n = nruns(N)
    cells = {**CELLS_REG, **{f'q{q}': [q] for q in (4, 8, 12, 64, 128, 256)}}
    T = compare_hc6(N, tag, '', cells, title, total)
    return N, n, T


def row_m22b():
    N, n, T = row_regime('m22b', 'm22b', '', 240, 0.002)
    T.to_csv('m22b_cells.csv', index=False)
    reg = T[T.cell.isin(CELLS_REG)]
    moved = reg[(reg.change.abs() > 0.002) | reg.flip]
    L = header('M22b summary: MinMax step fitted on the training rows only, full rerun of B (reading of RUNBOOK row M22b)', n, 240)
    L += [f'**Reading: the transductive step is {"material" if len(moved) else "immaterial"}** ({len(moved)} of {len(reg)} regime contrasts change by more than 0.002 or flip sign above 0.001); largest absolute change among regime contrasts {reg.change.abs().max():.4f}, among per-q contrasts {T[~T.cell.isin(CELLS_REG)].change.abs().max():.4f}. The pinned results of B are kept as reported.', '',
          '| contrast | encoder | cell | train-only | parts_b | change | flip |', '|---|---|---|---|---|---|---|']
    for r in T.itertuples():
        L.append(f'| {r.contrast} | {r.model} | {r.cell} | {r.new:+.4f} | {r.old:+.4f} | {r.change:+.4f} | {"yes" if r.flip else ""} |')
    write('.', 'm22b_summary.md', L)


def row_d20():
    nn = sum(nruns(load(f'parts_d20_{a}')) for a in ('first', 'last'))
    L = header('D20 summary: deterministic tie-break among near-equal CV candidates (reading of RUNBOOK row D20)', nn, 480)
    verdicts, allT = [], []
    Bd = load('parts_b', detail=True)
    for arm in ('first', 'last'):
        N = load(f'parts_d20_{arm}', '', detail=True)
        n = nruns(N)
        cells = {**CELLS_REG, **{f'q{q}': [q] for q in (4, 8, 12, 64, 128, 256)}}
        T = compare_hc6(N, arm, '', cells, '', 240)
        T['arm'] = arm
        allT.append(T)
        reg = T[T.cell.isin(CELLS_REG)]
        moved = reg[(reg.change.abs() > 0.002) | reg.flip]
        verdicts.append((arm, n, len(moved), len(reg), reg.change.abs().max() if len(reg) else np.nan))
        # share of changed picks
        sh = []
        for meth, key in (('fid_cv', lambda d: json.loads(d).get('beta_cv')), ('pqk_cv', lambda d: tuple(json.loads(d).get('pqk_cv', [None, None])))):
            a_ = N[N.method == meth][['model', 'q', 'seed', 'detail']].merge(Bd[Bd.method == meth][['model', 'q', 'seed', 'detail']], on=['model', 'q', 'seed'], suffixes=('', '_b'))
            ch = [key(x) != key(y) for x, y in zip(a_.detail, a_.detail_b) if isinstance(x, str) and isinstance(y, str) and x and y]
            sh.append(f'{meth} {np.mean(ch):.2f}' if ch else f'{meth} n/a')
        L += [f'## arm {arm}: runs {n} of 240{"" if n == 240 else " PARTIAL"}; share of runs whose pick changed: ' + ', '.join(sh), '']
    mat = any(v[2] for v in verdicts)
    L.insert(3, f'**Reading: the tie-break is {"material" if mat else "immaterial"}** ' + '; '.join(f'arm {a}: {m} of {t} regime contrasts moved (largest change {mx:.4f}), runs {n}' for a, n, m, t, mx in verdicts) + '.')
    L.insert(4, '')
    T = pd.concat(allT)
    T.to_csv('d20_cells.csv', index=False)
    L += ['| arm | contrast | encoder | cell | tie-break | parts_b | change | flip |', '|---|---|---|---|---|---|---|---|']
    for r in T[T.cell.isin(CELLS_REG)].itertuples():
        L.append(f'| {r.arm} | {r.contrast} | {r.model} | {r.cell} | {r.new:+.4f} | {r.old:+.4f} | {r.change:+.4f} | {"yes" if r.flip else ""} |')
    write('.', 'd20_summary.md', L)


def row_x03():
    N = load('parts_x03', '', full=False)
    n = nruns(N)
    cells = {f'q{q}': [q] for q in (8, 12, 64)}
    Wn, Wb = wide(N), wide(B)
    rows = []
    for a, b in HC6:
        for m in ENC:
            for cl, qs in cells.items():
                dn = cell_series(Wn[a] - Wn[b], m, qs) if a in Wn and b in Wn else pd.Series(dtype=float)
                db = cell_series(Wb[a] - Wb[b], m, qs)
                if len(dn):
                    sn, sb = sc_stats(dn), sc_stats(db)
                    rows.append(dict(contrast=f'{a} minus {b}', model=m, cell=cl, n=sn['n'], temporal=sn['mean'], lo=sn['lo'], hi=sn['hi'], random=sb['mean'], delta=sn['mean'] - sb['mean']))
    T = pd.DataFrame(rows)
    def cls(m, lo, hi):
        return 'ahead' if (m >= 0.002 and lo > 0) else 'behind' if (m <= -0.002 and hi < 0) else 'tied'
    T['cls_temporal'] = [cls(r.temporal, r.lo, r.hi) for r in T.itertuples()]
    rb = []
    for r in T.itertuples():
        db = cell_series(Wb[r.contrast.split(' minus ')[0]] - Wb[r.contrast.split(' minus ')[1]], r.model, cells[r.cell]); s = sc_stats(db)
        rb.append(cls(s['mean'], s['lo'], s['hi']))
    T['cls_random'] = rb
    T['ok'] = (T.cls_temporal == T.cls_random) | (T.delta.abs() <= 0.005)
    T.to_csv('x03_cells.csv', index=False)
    drop = []
    for m in ('rbf_cv', 'pqk_cv', 'fid_cv', 'HB_alignf', 'C7t_alignf'):
        for e in ENC:
            dn = cell_series(Wn[m], e, [8, 12, 64]); db = cell_series(Wb[m], e, [8, 12, 64])
            if len(dn):
                drop.append(f'{m} {e}: {dn.mean():.4f} (temporal) against {db.mean():.4f} (random split)')
    L = header('X03 summary: train 2008 to 2013, test 2014 to 2016 (reading of RUNBOOK row X03)', n, 120)
    L += [f'**Reading: the headline conclusions {"transfer under temporal shift" if T.ok.all() else "do not transfer under temporal shift"}** ({int((~T.ok).sum())} of {len(T)} cell contrasts differ in class and by more than 0.005).', '',
          'Mean test AUC (cells q = 8, 12, 64 pooled): ' + '; '.join(drop), '', '| contrast | encoder | cell | temporal | 95% interval | class | random split | class | delta |', '|---|---|---|---|---|---|---|---|---|']
    for r in T.itertuples():
        L.append(f'| {r.contrast} | {r.model} | {r.cell} | {r.temporal:+.4f} | [{r.lo:+.4f}, {r.hi:+.4f}] | {r.cls_temporal} | {r.random:+.4f} | {r.cls_random} | {r.delta:+.4f} |')
    write('.', 'x03_summary.md', L)


def row_p23():
    fs = sorted(glob.glob('parts_p23/res_*.csv'))
    D = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()
    D.to_csv('p23_cells.csv', index=False)
    G = D.groupby(['model', 'q', 'beta']).agg(seeds=('seed', 'nunique'), min_entry=('min_entry', 'min'), med_f64=('med_relerr_f64', 'median'), max_f64=('max_relerr_f64', 'max'), med_ld=('med_relerr_ld', 'median'),
                                               max_ld=('max_relerr_ld', 'max'), med_log=('med_relerr_log', 'median'), max_auc_diff=('auc_diff', 'max')).reset_index()
    ok = bool((G.med_f64 <= 1e-9).all() and (G.max_auc_diff <= 1e-4).all())
    L = [f'# P23 summary: precision of the 128 and 256 qubit kernels (reading of RUNBOOK row P23)', '', f'Runs: {D.seed.nunique() if len(D) else 0} seeds per cell, cells {len(G)} of 8{"" if len(G) == 8 and (G.seeds == 5).all() else " PARTIAL, not final"}.', '',
         f'**Reading: float64 is {"adequate" if ok else "NOT adequate"}** (median relative error of float64 at most 1e-9 in every cell: {bool((G.med_f64 <= 1e-9).all())}; largest AUC difference float64 against long double at most 1e-4: {bool((G.max_auc_diff <= 1e-4).all())}).', '',
         '| encoder | q | beta | seeds | smallest entry | median rel. err. f64 | max rel. err. f64 | median rel. err. long double | max rel. err. long double | median rel. err. log-domain | max AUC diff |', '|---|---|---|---|---|---|---|---|---|---|---|']
    for r in G.itertuples():
        L.append(f'| {r.model} | {r.q} | {r.beta} | {r.seeds} | {r.min_entry:.2e} | {r.med_f64:.1e} | {r.max_f64:.1e} | {r.med_ld:.1e} | {r.max_ld:.1e} | {r.med_log:.1e} | {r.max_auc_diff:.1e} |')
    write('.', 'p23_summary.md', L)


# ----------------------------------------------------------------------------- scores store: S18, C13, E17
def load_store():
    S = {}
    for m in ENC:
        for f in glob.glob(os.path.join(PRIVATE, f'{m}_q*_s*.npz')):
            b = os.path.basename(f)[len(m) + 2:-4]
            q, s = b.split('_s')
            S[(m, int(q), int(s))] = dict(np.load(f, allow_pickle=True))
    return S


def wauc(y, s, Wt):
    o = np.argsort(s, kind='mergesort')
    yo = y[o]
    Wo = Wt[:, o]
    wp, wn = Wo * (yo == 1), Wo * (yo == 0)
    cn = np.cumsum(wn, axis=1)
    return (wp * cn).sum(1) / np.maximum(wp.sum(1) * wn.sum(1), 1e-12)


def auc_safe(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s)) if min(y.sum(), len(y) - y.sum()) >= 5 else np.nan


def row_scores():
    S = load_store()
    R = 2000
    rng = np.random.RandomState(0)
    pairs = [('HB_cv_select', 'C7t_cv_select'), ('HB_alignf', 'C7t_alignf'), ('HB_cka_select', 'C7t_cka_select'), ('pqk_cv', 'rbf_cv'), ('fid_cv', 'rbf_cv'), ('HB_alignf', 'rbf_cv')]
    meths = sorted({x for p in pairs for x in p})
    boot = {}
    pt = {}
    for m in ENC:
        keys = sorted(k for k in S if k[0] == m)
        if not keys:
            continue
        subj = sorted({x for k in keys for x in S[k]['subject']})
        idx = {x: i for i, x in enumerate(subj)}
        C = rng.multinomial(len(subj), np.ones(len(subj)) / len(subj), size=R).astype(np.float64)
        per = {}
        for k in keys:
            d = S[k]
            cols = np.array([idx[x] for x in d['subject']])
            Wt = C[:, cols]
            for me in meths:
                per[(k[1], k[2], me)] = (wauc(d['y'], d['dec_' + me], Wt), auc_safe(d['y'], d['dec_' + me]))
        for rg, qs in CELLS_REG.items():
            for a, b in pairs:
                seeds = sorted({k[2] for k in keys if k[1] in qs})
                bd, pd_ = [], []
                for s in seeds:
                    if not all((q, s, a) in per for q in qs):
                        continue
                    bd.append(np.mean([per[(q, s, a)][0] - per[(q, s, b)][0] for q in qs], axis=0))
                    pd_.append(np.mean([per[(q, s, a)][1] - per[(q, s, b)][1] for q in qs]))
                if bd:
                    boot[(m, rg, a, b)] = np.mean(bd, axis=0)
                    pt[(m, rg, a, b)] = (float(np.mean(pd_)), len(bd), np.array(pd_))
    # parts_b seed t-intervals
    Wb = wide(B)
    rows = []
    for (m, rg, a, b), dist in boot.items():
        est, ns, pds = pt[(m, rg, a, b)]
        c95 = (float(np.percentile(dist, 2.5)), float(np.percentile(dist, 97.5)))
        c90 = (float(np.percentile(dist, 5)), float(np.percentile(dist, 95)))
        d = cell_series(Wb[a] - Wb[b], m, CELLS_REG[rg])
        st = sc_stats(d)
        t90 = sst.t.ppf(0.95, st['n'] - 1) * (d.std(ddof=1) / np.sqrt(st['n'])) if st['n'] > 2 else np.nan
        rows.append(dict(model=m, regime=rg, contrast=f'{a} minus {b}', estimate_store=est, seeds_store=ns, clus_lo95=c95[0], clus_hi95=c95[1], clus_lo90=c90[0], clus_hi90=c90[1],
                         t_mean_b=st['mean'], t_lo95=st['lo'], t_hi95=st['hi'], t_lo90=st['mean'] - t90, t_hi90=st['mean'] + t90, n_b=st['n']))
    T = pd.DataFrame(rows)
    def cl(lo, hi):
        return 'above 0' if lo > 0 else 'below 0' if hi < 0 else 'contains 0'
    if len(T):
        T['class_clustered'] = [cl(r.clus_lo95, r.clus_hi95) for r in T.itertuples()]
        T['class_t'] = [cl(r.t_lo95, r.t_hi95) for r in T.itertuples()]
        T['width_ratio'] = (T.clus_hi95 - T.clus_lo95) / (T.t_hi95 - T.t_lo95)
        T['changed'] = T.class_clustered != T.class_t
        T.to_csv('c13_intervals.csv', index=False)
        n_runs = len(S)
        held = (not T.changed.any()) and (T.width_ratio >= 0.5).all()
        L = ['# C13 summary: patient-clustered bootstrap intervals (reading of RUNBOOK row C13)', '', f'Store: {n_runs} of 240 runs{"" if n_runs == 240 else " PARTIAL, not final"}; 2000 resamples of the subject ids across all seeds of an encoder.', vtext(validity(load('parts_scores'), B, ['rbf_cv', 'pqk_cv', 'fid_cv', 'HB_cv_select', 'C7t_cv_select']))[1], '',
             f'**Reading: the intervals of B {"hold" if held else "do not all hold"}** ({int(T.changed.sum())} of {len(T)} contrasts change class; smallest clustered-to-seed width ratio {T.width_ratio.min():.2f}, largest {T.width_ratio.max():.2f}).', '',
             '| encoder | regime | contrast | estimate | clustered 95% | class | seed t 95% (parts_b) | class | width ratio |', '|---|---|---|---|---|---|---|---|---|']
        for r in T.itertuples():
            L.append(f'| {r.model} | {r.regime} | {r.contrast} | {r.estimate_store:+.4f} | [{r.clus_lo95:+.4f}, {r.clus_hi95:+.4f}] | {r.class_clustered} | [{r.t_lo95:+.4f}, {r.t_hi95:+.4f}] | {r.class_t} | {r.width_ratio:.2f} |')
        write('.', 'c13_summary.md', L)
        # E17
        M = 0.005
        er = []
        hc = [(a, b) for a, b in HC6]
        for m in ENC:
            for rg, qs in CELLS_REG.items():
                for a, b in hc:
                    d = cell_series(Wb[a] - Wb[b], m, qs)
                    st = sc_stats(d)
                    se = d.std(ddof=1) / np.sqrt(len(d))
                    p_lo = sst.t.sf((st['mean'] + M) / se, len(d) - 1)
                    p_hi = sst.t.sf((M - st['mean']) / se, len(d) - 1)
                    t90 = sst.t.ppf(0.95, len(d) - 1) * se
                    key = (m, rg, a, b)
                    if key in boot:
                        lo, hi = float(np.percentile(boot[key], 5)), float(np.percentile(boot[key], 95))
                        prim = 'cluster'
                    else:
                        lo, hi, prim = st['mean'] - t90, st['mean'] + t90, 't (no store)'
                    cls = 'equivalent' if (lo > -M and hi < M) else 'different' if (lo >= M or hi <= -M) else 'inconclusive'
                    er.append(dict(model=m, regime=rg, contrast=f'{a} minus {b}', mean=st['mean'], primary=prim, lo90=lo, hi90=hi, class_primary=cls, t_lo90=st['mean'] - t90, t_hi90=st['mean'] + t90,
                                   class_t='equivalent' if (st['mean'] - t90 > -M and st['mean'] + t90 < M) else 'other', tost_p=float(max(p_lo, p_hi))))
        E = pd.DataFrame(er)
        E['tost_p_holm'] = holm(E.tost_p.values)
        E.to_csv('e17_tests.csv', index=False)
        L = ['# E17 summary: equivalence tests, margin 0.005 AUC (reading of RUNBOOK row E17)', '', f'Primary interval: 90 percent clustered interval (scores store, {n_runs} of 240 runs){"" if n_runs == 240 else " PARTIAL, not final"}; contrasts without a store entry (the `bar_cvsel` one) use the 90 percent t-interval.', '',
             '**Reading: ' + ', '.join(f'{k} {int((E.class_primary == k).sum())}' for k in ('equivalent', 'different', 'inconclusive')) + f' of {len(E)} contrasts.** Equivalent by the t-interval over seeds of parts_b: {int((E.class_t == "equivalent").sum())} of {len(E)}.', '',
             '| encoder | regime | contrast | mean | primary | 90% interval | class | t 90% | TOST p (Holm) |', '|---|---|---|---|---|---|---|---|---|']
        for r in E.itertuples():
            L.append(f'| {r.model} | {r.regime} | {r.contrast} | {r.mean:+.4f} | {r.primary} | [{r.lo90:+.4f}, {r.hi90:+.4f}] | {r.class_primary} | {r.class_t} | {r.tost_p_holm:.3f} |')
        write('.', 'e17_summary.md', L)
    # S18
    from sklearn.metrics import brier_score_loss
    rows = []
    for k, d in S.items():
        age = d['age']
        groups = {'F': d['gender'] == 'F', 'M': d['gender'] == 'M', 'age<50': age < 50, 'age50-64': (age >= 50) & (age < 65), 'age>=65': age >= 65}
        for me in ('pqk_cv', 'fid_cv', 'rbf_cv', 'HB_alignf', 'C7t_alignf', 'HB_cv_select', 'C7t_cv_select'):
            p = np.clip(d['prob_' + me], 1e-6, 1 - 1e-6)
            y = d['y']
            bins = np.minimum((p * 10).astype(int), 9)
            ece = sum(abs(y[bins == b].mean() - p[bins == b].mean()) * (bins == b).mean() for b in range(10) if (bins == b).any())
            lg = np.log(p / (1 - p))
            slope = float(LR_slope(lg, y))
            r = dict(model=k[0], q=k[1], seed=k[2], method=me, brier=float(brier_score_loss(y, p)), ece=float(ece), slope=slope)
            for g, mk in groups.items():
                r['auc_' + g] = auc_safe(y[mk], d['dec_' + me][mk])
            rows.append(r)
    A = pd.DataFrame(rows)
    if len(A):
        A.to_csv('s18_runs.csv', index=False)
        gcols = [c for c in A.columns if c.startswith('auc_')]
        cell = []
        for m in ENC:
            for rg, qs in CELLS_REG.items():
                sub = A[(A.model == m) & A.q.isin(qs)]
                for me, g in sub.groupby('method'):
                    cell.append(dict(model=m, regime=rg, method=me, runs=len(g), brier=g.brier.mean(), ece=g.ece.mean(), slope=g.slope.mean(), **{c: g[c].mean() for c in gcols}))
        Cc = pd.DataFrame(cell)
        Cc.to_csv('s18_cells.csv', index=False)
        bad = []
        for m in ENC:
            for rg in CELLS_REG:
                for a, b in [p for p in pairs if p[1] != 'rbf_cv' or p[0] in ('pqk_cv', 'fid_cv')]:
                    if a not in set(Cc.method) or b not in set(Cc.method) or a == 'HB_alignf' and b == 'rbf_cv':
                        continue
                    x = Cc[(Cc.model == m) & (Cc.regime == rg) & (Cc.method == a)]
                    y_ = Cc[(Cc.model == m) & (Cc.regime == rg) & (Cc.method == b)]
                    if len(x) and len(y_):
                        db = float(x.brier.iloc[0] - y_.brier.iloc[0])
                        dg = max(abs(float(x[c].iloc[0] - y_[c].iloc[0])) for c in gcols if not np.isnan(x[c].iloc[0]) and not np.isnan(y_[c].iloc[0]))
                        if abs(db) > 0.003 or dg > 0.01:
                            bad.append(f'{m} {rg} {a} vs {b}: Brier {db:+.4f}, largest subgroup AUC difference {dg:.4f}')
        n_runs = len(S)
        L = ['# S18 summary: Brier score, calibration and subgroup AUC (reading of RUNBOOK row S18)', '', f'Store: {n_runs} of 240 runs{"" if n_runs == 240 else " PARTIAL, not final"}.', '',
             f'**Reading: the methods {"differ" if bad else "do not differ"} in calibration or subgroup behaviour** (pairs outside the thresholds: {len(bad)}).' + ('' if not bad else ' ' + '; '.join(bad)), '',
             '| encoder | regime | method | Brier | ECE | slope | ' + ' | '.join(gcols) + ' |', '|---|---|---|---|---|---|' + '---|' * len(gcols)]
        for _, r in Cc.iterrows():
            L.append(f'| {r["model"]} | {r["regime"]} | {r["method"]} | {r["brier"]:.4f} | {r["ece"]:.4f} | {r["slope"]:.2f} | ' + ' | '.join(f'{r[c]:.3f}' for c in gcols) + ' |')
        write('.', 's18_summary.md', L)


def LR_slope(lg, y):
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=1e6).fit(lg[:, None], y).coef_[0, 0]


ROWS = dict(l55=row_l55, l56=row_l56, l57=row_l57, k09=row_k09, t07=row_t07, o08=row_o08, w27=row_w27, scores=row_scores, s18=row_scores, c13=row_scores, e17=row_scores, d20=row_d20, p23=row_p23, m22b=row_m22b, x03=row_x03)

if __name__ == '__main__':
    want = sys.argv[1:] or ['all']
    done = set()
    for w in (list(dict.fromkeys(ROWS.values())) if want == ['all'] else [ROWS[x] for x in want]):
        if w in done:
            continue
        done.add(w)
        try:
            w()
            print('wrote', w.__name__)
        except Exception as e:
            print('FAILED', w.__name__, repr(e))
