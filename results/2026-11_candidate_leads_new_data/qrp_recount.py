#!/usr/bin/env python
"""
qrp_recount.py: independent second count of run 17 (results/2026-11_candidate_leads_new_data).

Written from PREREGISTRATION.md (sections 1, 2, 4, 5) and the part format of qrp_run.py only. It does not import
qrp_common.py and was written without reading qrp_aggregate.py or qrp_readme.py.

  python qrp_recount.py --parts DIR --census lca_lead_candidates.csv [--out qrp_recount.csv]
  python qrp_recount.py ... --compare qrp_cells.csv qrp_family_test.csv
  python qrp_recount.py ... --check stored_as_draw,stored     (pipeline-check parts: seeds in place of draws)
  python qrp_recount.py --selftest

Output: one row per cell, reading and comparator (the comparator of the stored lead, and the strongest comparator of
the cell in its own Holm family), plus rows for the family test of family B (equal weight per cell, and one entry per
distinct arm, label and encoder) for every reading of family B.
"""
import argparse
import glob
import itertools
import os
import shutil
import sys

import numpy as np
import pandas as pd

ALPHA = 0.05
TOL = 1e-12                  # tie tolerance of the sign-flip test, as in aggregate_b01.py
N_MC, MC_CHUNK = 200000, 20000

# The 16 cells, section 1 of the preregistration: no, family (A, B, P), source family of the unit (b, fs, pub), encoder,
# label, arm, comparator of the stored lead, strongest comparator of the cell, metric, qubits, labelled training rows
# (0 = all), training subsamples.
CELLS = [
    (1, 'A', 'b', 'medsiglip-448-v2', 'insurance', 'fid_cv', 'rbf_cv', 'rbf_cv', 'f1', [4, 8], 100, [0]),
    (2, 'A', 'b', 'rad-dino', 'insurance', 'fid_cv', 'rbf_cv', 'rbf_cv', 'f1', [4, 8], 100, [0]),
    (3, 'A', 'b', 'rad-dino', 'insurance', 'HB_alignf', 'C7t_alignf', 'C7t_alignf', 'f1', [4, 8], 200, [0]),
    (4, 'A', 'b', 'medsiglip-448-v2', 'insurance', 'fid_cv', 'rbf_cv', 'rbf_cv', 'auc', [4, 8], 100, [1, 2, 3, 4]),
    (5, 'B', 'b', 'rad-dino', 'Lung Opacity', 'HB_alignf', 'C7_alignf', 'C7t_alignf', 'f1', [4, 8, 12], 0, [0]),
    (6, 'B', 'b', 'rad-dino', 'Lung Opacity', 'HB_alignf', 'C7t_alignf', 'C7t_alignf', 'f1', [4, 8, 12], 0, [0]),
    (7, 'B', 'b', 'rad-dino', 'Cardiomegaly', 'HB_cka_select', 'C7t_cka_select', 'C7t_cka_select', 'auc', [64, 128, 256], 0, [0]),
    (8, 'B', 'b', 'rad-dino', 'Lung Opacity', 'HB_cka_select', 'C7t_cka_select', 'C7t_cka_select', 'auc', [64, 128, 256], 0, [0]),
    (9, 'B', 'b', 'medsiglip-448-v2', 'No Finding', 'HB_alignf', 'C7t_alignf', 'C7t_alignf', 'auc', [64, 128, 256], 0, [0]),
    (10, 'B', 'b', 'medsiglip-448-v2', 'No Finding', 'HB_cka_select', 'C7t_cka_select', 'C7t_cka_select', 'auc', [64, 128, 256], 0, [0]),
    (11, 'B', 'fs', 'rad-dino', 'insurance', 'q_exact', 'rbf_cv', 'rbf_cv', 'auc', [128], 0, [0]),
    (12, 'P', 'pub', 'dyrk1a', 'public', 'HB_avg', 'C7t_avg', 'C7t_avg', 'auc', [64], 0, [0]),
    (13, 'P', 'pub', 'dyrk1a', 'public', 'HB_avg', 'rbf_cv', 'C7t_avg', 'auc', [64], 0, [0]),
    (14, 'B', 'b', 'rad-dino', 'Lung Opacity', 'H7_cka_select', 'C7_cka_select', 'C7_cka_select', 'auc', [4, 8, 12], 0, [0]),
    (15, 'B', 'b', 'rad-dino', 'Lung Opacity', 'H7_alignf', 'C7_alignf', 'C7_alignf', 'auc', [4, 8, 12], 0, [0]),
    (16, 'B', 'b', 'rad-dino', 'Support Devices', 'H7_alignf', 'C7_alignf', 'C7_alignf', 'auc', [4, 8, 12], 0, [0]),
]
CELLS = [dict(zip(('no', 'fam', 'src_family', 'model', 'label', 'arm', 'comp', 'strongest', 'metric', 'qs', 'ntrain', 'subs'), c)) for c in CELLS]
# census names of the finite-shot arms
CENSUS_NAME = {'q_exact': 'qsvm_rule (exact)', 'rbf_cv': 'svm_rbf_cv'}

# Readings, section 2: name, family, draw set, scaling, role, what is read (verdict or word), draws planned
READINGS = [
    ('A primary', 'A', 'A20', 'source', 'primary', 'verdict', 20),
    ('A training rows only', 'A', 'A20', 'train_only', 'secondary', 'verdict', 20),
    ('A stored-size construction', 'A', 'B7', 'source', 'sensitivity', 'word', 7),
    ('A stored-size construction, training rows only', 'A', 'B7', 'train_only', 'sensitivity', 'word', 7),
    ('B primary', 'B', 'B7', 'source', 'primary', 'word', 7),
    ('B training rows only', 'B', 'B7', 'train_only', 'secondary', 'word', 7),
    ('B approximate, 20 draws', 'B', 'C20', 'source', 'secondary, approximate', 'word', 20),
    ('public primary', 'P', 'P', 'source', 'primary', 'verdict', 100),
    ('public training rows only', 'P', 'P', 'train_only', 'secondary', 'verdict', 100),
]
CHECK_READINGS = [
    ('check A', 'A', 'CHK', 'source', 'check', 'verdict', 0),
    ('check B', 'B', 'CHK', 'source', 'check', 'word', 0),
    ('check public', 'P', 'CHK', 'source', 'check', 'verdict', 0),
]
READING_COLS = ('reading', 'fam', 'dset', 'scaling', 'role', 'read_as', 'planned')
UNIT = ['dset', 'scaling', 'family', 'model', 'q', 'label', 'ntrain_arg', 'sub', 'd']


# ----------------------------------------------------------------------------- tests
def signflip(d, n_mc=N_MC, seed=0, exact_max=20):
    """Paired sign-flip test of the mean. Returns (p one-sided above 0, p one-sided below 0, p two-sided).
    Exact (all 2^n patterns) for n <= exact_max; otherwise the Monte Carlo test of aggregate_b01.py: default_rng(seed),
    rng.choice([-1, 1]) in blocks of 20,000 rows, p = (hits + 1) / (n_mc + 1). Two-sided: |null mean| >= |observed|."""
    d = np.asarray(d, float)
    n = len(d)
    if n == 0:
        return np.nan, np.nan, np.nan
    obs = float(np.mean(d))
    if np.allclose(d, 0):
        return 1.0, 1.0, 1.0
    ge = le = ab = tot = 0
    if n <= exact_max:
        bits = np.arange(n)
        step = 1 << 16
        for start in range(0, 1 << n, step):
            idx = np.arange(start, min(start + step, 1 << n))[:, None]
            s = 1.0 - 2.0 * ((idx >> bits) & 1)
            null = (s * d[None, :]).mean(axis=1)
            ge += int((null >= obs - TOL).sum())
            le += int((null <= obs + TOL).sum())
            ab += int((np.abs(null) >= abs(obs) - TOL).sum())
            tot += len(idx)
        return ge / tot, le / tot, ab / tot
    rng = np.random.default_rng(seed)
    for _ in range(n_mc // MC_CHUNK):
        null = (rng.choice([-1.0, 1.0], size=(MC_CHUNK, n)) * d[None, :]).mean(axis=1)
        ge += int((null >= obs - TOL).sum())
        le += int((null <= obs + TOL).sum())
        ab += int((np.abs(null) >= abs(obs) - TOL).sum())
        tot += MC_CHUNK
    return (ge + 1) / (tot + 1), (le + 1) / (tot + 1), (ab + 1) / (tot + 1)


def holm(p):
    """Holm step-down adjusted p-values (capped at 1)."""
    p = np.asarray(p, float)
    order = np.argsort(p, kind='stable')
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for i, k in enumerate(order):
        run = max(run, (m - i) * p[k])
        adj[k] = min(1.0, run)
    return adj


def boot90(d, seed=0):
    d = np.asarray(d, float)
    if len(d) == 0:
        return np.nan, np.nan
    m = np.random.default_rng(seed).choice(d, size=(10000, len(d)), replace=True).mean(axis=1)
    return float(np.percentile(m, 5)), float(np.percentile(m, 95))


def t_interval(d, level):
    from scipy import stats
    d = np.asarray(d, float)
    if len(d) < 2:
        return np.nan, np.nan
    h = float(stats.t.ppf(0.5 + level / 2, len(d) - 1)) * float(d.std(ddof=1)) / np.sqrt(len(d))
    return float(d.mean() - h), float(d.mean() + h)


def verdict(mean, holm_one, holm_two):
    if mean > 0 and holm_one < ALPHA:
        return 'replicated'
    if mean < 0 and holm_two < ALPHA:
        return 'contradicted'
    return 'not replicated'


def word(mean, p_one, p_two):
    if mean > 0 and p_one < ALPHA:
        return 'ahead on new patients (unadjusted)'
    if mean < 0 and p_two < ALPHA:
        return 'behind on new patients (unadjusted)'
    return 'not separated'


def family_statement(mean, p_one, p_two):
    if mean > 0 and p_one < ALPHA:
        return 'the stored leads carry over as a set'
    if mean < 0 and p_two < ALPHA:
        return 'the stored leads are reversed as a set'
    return 'not shown that the stored leads carry over'


# ----------------------------------------------------------------------------- inputs
def read_census(path):
    """Stored lead (lead_main) of the 16 cells; rows in the order of the file, No = row + 1. Stops on a mismatch with CELLS."""
    c = pd.read_csv(path)
    assert len(c) == 16, len(c)
    leads = {}
    for i, (cell, (_, r)) in enumerate(zip(CELLS, c.iterrows())):
        assert cell['no'] == i + 1
        assert r['metric'] == cell['metric'], (cell['no'], r['metric'])
        assert r['quantum_arm'] == (CENSUS_NAME[cell['arm']] if cell['src_family'] == 'fs' else cell['arm']), (cell['no'], r['quantum_arm'])
        assert r['comparator'] == (CENSUS_NAME[cell['comp']] if cell['src_family'] == 'fs' else cell['comp']), (cell['no'], r['comparator'])
        assert r['strongest_comparator_in_table'] == (CENSUS_NAME[cell['strongest']] if cell['src_family'] == 'fs' else cell['strongest']), (cell['no'], r['strongest_comparator_in_table'])
        if cell['src_family'] != 'pub':
            assert r['encoder'] == cell['model'] and r['data_or_label'] == cell['label'], (cell['no'], r['encoder'], r['data_or_label'])
        leads[cell['no']] = float(r['lead_main'])
    return leads


def read_parts(folder, check_modes=None):
    """All part files of the folder as one table of test metrics per unit and method. In production only the modes draw
    and public are read (public gets the draw set name P). With check_modes, units of these modes are read instead, the
    seed takes the place of the draw and the draw set is called CHK (for a unit in several modes the first listed mode wins)."""
    frames = []
    for f in sorted(glob.glob(os.path.join(folder, '*.csv'))):
        df = pd.read_csv(f, dtype=str, keep_default_na=False)
        df['part_file'] = os.path.basename(f)
        frames.append(df)
    if not frames:
        sys.exit(f'no part file in {folder}')
    df = pd.concat(frames, ignore_index=True)
    for k in ('q', 'ntrain_arg', 'sub', 'd'):
        df[k] = df[k].astype(int)
    for k in ('f1', 'auc'):
        df[k] = pd.to_numeric(df[k], errors='coerce')
    if check_modes:
        rank = {m: i for i, m in enumerate(check_modes)}
        df = df[df['mode'].isin(rank)].copy()
        df['rank'] = df['mode'].map(rank)
        u = ['family', 'scaling', 'model', 'q', 'label', 'ntrain_arg', 'sub', 'd']
        best = df.groupby(u)['rank'].transform('min')
        df = df[df['rank'] == best].drop(columns='rank')
        df['dset'] = 'CHK'
    else:
        df = df[df['mode'].isin(['draw', 'public'])].copy()
        df.loc[df['mode'] == 'public', 'dset'] = 'P'
    # one value per unit, method and source script; a unit present twice must carry the same numbers
    key = UNIT + ['src', 'method']
    dup = df[df.duplicated(key, keep=False)]
    if len(dup):
        spread = dup.groupby(key)[['f1', 'auc']].agg(lambda s: s.max() - s.min() if s.notna().all() else (0.0 if s.isna().all() else np.inf))
        if (spread.to_numpy() > 0).any():
            sys.exit(f'units present more than once with different numbers: {int((spread.to_numpy() > 0).any(axis=1).sum())}')
        df = df.drop_duplicates(key)
    return df


def metric_table(df):
    """{unit + method: {'f1':, 'auc':}} taking run_b (or fs_run) rows first, run_c7m rows only for methods run_b lacks.
    Where both scripts give a method, their values are checked to be equal."""
    pref = {'run_b': 0, 'fs_run': 0, 'run_c7m': 1}
    df = df.assign(_r=df['src'].map(pref).fillna(2)).sort_values('_r', kind='stable')
    both = df[df.duplicated(UNIT + ['method'], keep=False)]
    n_diff = 0
    if len(both):
        g = both.groupby(UNIT + ['method'])[['f1', 'auc']]
        n_diff = int(((g.max() - g.min()).abs() > 1e-12).any(axis=1).sum())
    df = df.drop_duplicates(UNIT + ['method'], keep='first')
    tab = {}
    for r in df[UNIT + ['method', 'f1', 'auc']].itertuples(index=False):
        tab[tuple(r[:len(UNIT) + 1])] = {'f1': r[-2], 'auc': r[-1]}
    return tab, n_diff


def cell_draws(tab, cell, dset, scaling, comp, draws_seen):
    """Per draw, the mean over the units of the cell of metric(arm) minus metric(comp), and of each arm. A draw counts only
    if every unit has a finite value for both methods (completeness rule of section 4)."""
    out = {}
    for d in sorted(draws_seen):
        diffs, a_vals, c_vals, ok = [], [], [], True
        for sub in cell['subs']:
            for q in cell['qs']:
                u = (dset, scaling, cell['src_family'], cell['model'], q, cell['label'], cell['ntrain'], sub, d)
                a, c = tab.get(u + (cell['arm'],)), tab.get(u + (comp,))
                if a is None or c is None or not np.isfinite(a[cell['metric']]) or not np.isfinite(c[cell['metric']]):
                    ok = False
                    break
                a_vals.append(a[cell['metric']])
                c_vals.append(c[cell['metric']])
                diffs.append(a[cell['metric']] - c[cell['metric']])
            if not ok:
                break
        if ok:
            out[d] = (float(np.mean(diffs)), float(np.mean(a_vals)), float(np.mean(c_vals)))
    return out


# ----------------------------------------------------------------------------- recount
def recount(df, leads, readings):
    tab, n_diff = metric_table(df)
    if n_diff:
        print(f'warning: {n_diff} unit and method pairs differ between run_b and run_c7m (run_b taken)')
    rows, fam_rows = [], []
    for rd in readings:
        R = dict(zip(READING_COLS, rd))
        sub = df[(df['dset'] == R['dset']) & (df['scaling'] == R['scaling'])]
        cells = [c for c in CELLS if c['fam'] == R['fam']]
        per_draw = {}
        for role in ('stored lead', 'strongest'):
            block = []
            for c in cells:
                comp = c['comp'] if role == 'stored lead' else c['strongest']
                seen = set(sub[(sub['family'] == c['src_family']) & (sub['model'] == c['model']) & (sub['label'] == c['label'])
                               & (sub['ntrain_arg'] == c['ntrain'])]['d'])
                dd = cell_draws(tab, c, R['dset'], R['scaling'], comp, seen)
                if role == 'stored lead':
                    per_draw[c['no']] = {d: v[0] for d, v in dd.items()}
                x = np.array([v[0] for v in dd.values()])
                p1, pl, p2 = signflip(x)
                lo, hi = boot90(x)
                t90 = t_interval(x, 0.90)
                t95 = t_interval(x, 0.95)
                mean = float(x.mean()) if len(x) else np.nan
                block.append(dict(
                    row_type='cell', no=c['no'], family=R['fam'], reading=R['reading'], role=R['role'], draw_set=R['dset'], scaling=R['scaling'],
                    comparator_role=role, arm=c['arm'], comparator=comp, metric=c['metric'],
                    draws=len(x), draws_planned=R['planned'], draws_seen=len(seen), draws_used=';'.join(str(d) for d in dd),
                    mean_arm=float(np.mean([v[1] for v in dd.values()])) if dd else np.nan,
                    mean_comparator=float(np.mean([v[2] for v in dd.values()])) if dd else np.nan,
                    mean_difference=mean, stored_lead=leads[c['no']], share_of_stored_lead=mean / leads[c['no']] if len(x) else np.nan,
                    draws_ahead=int((x > 0).sum()), draws_tied=int((x == 0).sum()), draws_behind=int((x < 0).sum()),
                    p_one_sided=p1, p_below=pl, p_two_sided=p2, boot90_lo=lo, boot90_hi=hi, t90_lo=t90[0], t90_hi=t90[1], t95_lo=t95[0], t95_hi=t95[1]))
            # Holm inside the family and reading (and comparator role); a cell without draws enters with p = 1
            p1 = np.array([b['p_one_sided'] for b in block], float)
            p2 = np.array([b['p_two_sided'] for b in block], float)
            h1 = holm(np.where(np.isfinite(p1), p1, 1.0))
            h2 = holm(np.where(np.isfinite(p2), p2, 1.0))
            for b, a1, a2 in zip(block, h1, h2):
                b['family_size'] = len(block)
                b['p_holm_one_sided'], b['p_holm_two_sided'] = float(a1), float(a2)
                if b['draws'] == 0:
                    b['verdict_or_word'] = 'no complete draw'
                elif R['read_as'] == 'verdict':
                    b['verdict_or_word'] = verdict(b['mean_difference'], a1, a2)
                else:
                    b['verdict_or_word'] = word(b['mean_difference'], b['p_one_sided'], b['p_two_sided'])
            rows += block
        if R['fam'] == 'B':
            fam_rows += family_test(per_draw, leads, R)
    return pd.DataFrame(rows), pd.DataFrame(fam_rows)


def family_test(per_draw, leads, R):
    """Section 4 (i): share of the stored lead per cell and draw, mean over the cells per draw, exact sign-flip over the
    draws. Only draws in which all cells of the family are complete are used."""
    nos = sorted(per_draw)
    common = sorted(set.intersection(*[set(per_draw[n]) for n in nos])) if nos else []
    share = {n: {d: per_draw[n][d] / leads[n] for d in common} for n in nos}
    # distinct arm, label and encoder: cells 5 and 6 are one entry
    cell = {c['no']: c for c in CELLS}
    groups = {}
    for n in nos:
        groups.setdefault((cell[n]['arm'], cell[n]['label'], cell[n]['model']), []).append(n)
    versions = {
        'equal weight per cell': [[n] for n in nos],
        'one entry per distinct arm, label and encoder': list(groups.values()),
    }
    out = []
    for name, entries in versions.items():
        x = np.array([np.mean([np.mean([share[n][d] for n in e]) for e in entries]) for d in common]) if common else np.array([])
        p1, pl, p2 = signflip(x)
        lo, hi = boot90(x)
        t95 = t_interval(x, 0.95)
        mean = float(x.mean()) if len(x) else np.nan
        out.append(dict(row_type='family test', family='B', reading=R['reading'], role=R['role'], draw_set=R['dset'], scaling=R['scaling'],
                        version=name, entries=len(entries), entry_cells='|'.join('+'.join(str(n) for n in e) for e in entries),
                        draws=len(x), draws_used=';'.join(str(d) for d in common), mean_share=mean,
                        p_one_sided=p1, p_below=pl, p_two_sided=p2, t95_lo=t95[0], t95_hi=t95[1], boot90_lo=lo, boot90_hi=hi,
                        share_per_draw=';'.join(f'{v:.6g}' for v in x),
                        statement=family_statement(mean, p1, p2) if len(x) else 'no complete draw'))
    return out


# ----------------------------------------------------------------------------- comparison with the main pipeline
ALIASES = {
    'no': ['no', 'cell_no', 'cell', 'n'],
    'reading': ['reading', 'reading_name'],
    'comparator_role': ['comparator_role', 'against', 'comparator_kind', 'vs', 'role_of_comparator', 'comparison'],
    'version': ['version', 'weighting', 'weights', 'kind', 'variant'],
    'draws': ['draws', 'n_draws', 'n'],
    'mean_difference': ['mean_difference', 'mean_diff', 'mean', 'difference', 'diff_mean'],
    'mean_share': ['mean_share', 'share', 'mean_share_of_lead'],
    'p_one_sided': ['p_one_sided', 'p_one', 'p1', 'p_better', 'p_unadjusted_one_sided', 'p_greater'],
    'p_two_sided': ['p_two_sided', 'p_two', 'p2', 'p_unadjusted_two_sided'],
    'p_holm_one_sided': ['p_holm_one_sided', 'holm_one_sided', 'p_holm_one', 'holm_p_one_sided', 'holm_better'],
    'p_holm_two_sided': ['p_holm_two_sided', 'holm_two_sided', 'p_holm_two', 'holm_p_two_sided'],
    'verdict_or_word': ['verdict_or_word', 'verdict', 'word', 'standing_word'],
    'statement': ['statement'],
}
TOLS = {'mean_difference': 1e-12, 'mean_share': 1e-12, 'p_one_sided': 1e-9, 'p_two_sided': 1e-9, 'p_holm_one_sided': 1e-9, 'p_holm_two_sided': 1e-9, 'draws': 0}


def norm(s):
    return ''.join(ch for ch in str(s).lower() if ch.isalnum())


def find_col(cols, mine, overrides):
    if mine in overrides:
        return overrides[mine] if overrides[mine] in cols else None
    by = {norm(c): c for c in cols}
    for a in ALIASES.get(mine, [mine]):
        if norm(a) in by:
            return by[norm(a)]
    return None


def norm_role(v):
    v = norm(v)
    return 'strongest' if 'strong' in v else 'stored lead'


def norm_version(v):
    v = norm(v)
    return 'entry' if ('distinct' in v or 'entry' in v or 'entries' in v) else 'equal'


def compare(mine_cells, mine_fam, files, overrides):
    bad = {}
    for f in files:
        theirs = pd.read_csv(f, keep_default_na=False)
        cols = list(theirs.columns)
        is_fam = find_col(cols, 'no', overrides) is None or find_col(cols, 'mean_share', overrides) is not None
        mine = mine_fam.copy() if is_fam else mine_cells.copy()
        print(f'\n== {f}: compared as {"family test" if is_fam else "cells"} ({len(theirs)} rows, mine {len(mine)})')
        keys = ['reading', 'version'] if is_fam else ['no', 'reading', 'comparator_role']
        kmap = {k: find_col(cols, k, overrides) for k in keys}
        for k, c in kmap.items():
            print(f'  key {k} -> {c}')
        if kmap['reading'] is None or (not is_fam and kmap['no'] is None):
            print('  cannot match rows: key column missing (use --map)')
            continue
        t = pd.DataFrame({k: theirs[c] for k, c in kmap.items() if c is not None})
        if is_fam:
            mine['version'] = mine['version'].map(norm_version)
            t['version'] = t['version'].map(norm_version) if 'version' in t else 'equal'
        else:
            t['no'] = t['no'].astype(int)
            mine['comparator_role'] = mine['comparator_role'].map(norm_role)
            t['comparator_role'] = t['comparator_role'].map(norm_role) if 'comparator_role' in t else 'stored lead'
        t['reading'] = t['reading'].astype(str).str.strip()
        vals = [v for v in ('draws', 'mean_share' if is_fam else 'mean_difference', 'p_one_sided', 'p_two_sided') + (
            ('statement',) if is_fam else ('p_holm_one_sided', 'p_holm_two_sided', 'verdict_or_word'))]
        vmap = {v: find_col(cols, v, overrides) for v in vals}
        for v, c in vmap.items():
            if c is not None:
                t['their_' + v] = theirs[c]
        if t.duplicated(keys).any():
            print(f'  warning: {int(t.duplicated(keys).sum())} duplicated keys in {f}; first row of each kept')
            t = t.drop_duplicates(keys)
        m = mine.merge(t, on=keys, how='outer', indicator=True)
        print(f'  rows matched {int((m._merge == "both").sum())}, only mine {int((m._merge == "left_only").sum())}, only theirs {int((m._merge == "right_only").sum())}')
        m = m[m._merge == 'both']
        for v, c in vmap.items():
            if c is None:
                print(f'  {v}: no column in {os.path.basename(f)}')
                continue
            a, b = m[v], m['their_' + v]
            if v in TOLS:
                a = pd.to_numeric(a, errors='coerce').astype(float)
                b = pd.to_numeric(b, errors='coerce').astype(float)
                ok = (np.abs(a - b) <= TOLS[v]) | (a.isna() & b.isna())
            else:
                ok = a.astype(str).str.strip() == b.astype(str).str.strip()
            print(f'  {v} ({c}): agree {int(ok.sum())}, disagree {int((~ok).sum())}')
            bad[(os.path.basename(f), v)] = int((~ok).sum())
            for _, r in m[~ok].head(5).iterrows():
                print(f'    {tuple(r[k] for k in keys)}: mine {r[v]!r}, theirs {r["their_" + v]!r}')
    return bad


# ----------------------------------------------------------------------------- self test with known answers
def selftest():
    import tempfile
    # exact sign-flip, known answers
    p = signflip([1.0] * 7)
    assert p[0] == 1 / 128 and p[2] == 2 / 128 and p[1] == 1.0, p
    p = signflip([1, 1, 1, 1, 1, 1, -0.5])     # sums >= 5.5 only for (all +) and (-0.5 flipped)
    assert p[0] == 2 / 128 and p[2] == 4 / 128, p
    p = signflip([1.0] * 20)
    assert p[0] == 2.0 ** -20 and p[2] == 2.0 ** -19, p
    p = signflip([0.0] * 7)
    assert p == (1.0, 1.0, 1.0)
    rs = np.random.RandomState(1)
    for n in (5, 7, 10):                        # against a plain enumeration with itertools
        d = rs.normal(0.01, 0.02, n)
        s = np.array(list(itertools.product([-1.0, 1.0], repeat=n)))
        null = (s * d).mean(axis=1)
        ref = (np.mean(null >= d.mean() - TOL), np.mean(null <= d.mean() + TOL), np.mean(np.abs(null) >= abs(d.mean()) - TOL))
        assert np.allclose(signflip(d), ref, atol=0, rtol=0), (signflip(d), ref)
    d = np.array([0.1, -0.2, 0.3, 0.05, -0.05, 0.2, 0.1])  # symmetric null: two-sided = 2 x smaller tail when mean != 0
    p = signflip(d)
    assert abs(p[2] - 2 * min(p[0], p[1])) < 1e-15, p
    # Monte Carlo branch against the code of aggregate_b01.py (copied: rng.choice in blocks of 20,000)
    d = rs.normal(0.002, 0.01, 100)
    rng = np.random.default_rng(0)
    ge = 0
    for _ in range(10):
        ge += int(((rng.choice([-1.0, 1.0], size=(20000, 100)) * d[None, :]).mean(axis=1) >= d.mean() - 1e-12).sum())
    assert signflip(d)[0] == (1 + ge) / 200001
    assert signflip(np.full(100, 0.01))[0] == 1 / 200001
    # Holm, known answer
    h = holm([0.01, 0.04, 0.03, 0.005])
    assert np.allclose(h, [0.03, 0.06, 0.06, 0.02]), h
    assert np.allclose(holm([0.5, 0.9]), [1.0, 1.0])          # monotone: the larger p cannot fall below the smaller one's
    assert np.allclose(holm([0.02, 0.03]), [0.04, 0.04])
    assert np.allclose(holm([0.01, 0.01, 0.01]), [0.03, 0.03, 0.03])
    print('tests of signflip and holm: ok')

    # synthetic parts of every reading with planted differences
    tmp = tempfile.mkdtemp(prefix='selftest_', dir=os.path.dirname(os.path.abspath(__file__)))
    leads = {c['no']: 0.01 for c in CELLS}
    rs = np.random.RandomState(7)
    planted = {1: 0.05, 2: -0.05, 3: 0.0, 4: 'noise', 12: 0.01, 13: 0.01}     # 12 and 13 share the arm and its fits

    def ut(q):
        return (q - 6) * 1e-4 if q <= 12 else 0.0
    for c in CELLS:
        if c['fam'] == 'B':
            planted[c['no']] = 0.004 if c['no'] != 11 else -0.002
    rows = []
    for rd in READINGS:
        R = dict(zip(READING_COLS, rd))
        for d in range(R['planned']):
            for c in CELLS:
                if c['fam'] != R['fam']:
                    continue
                for sub in c['subs']:
                    for q in c['qs']:
                        base = dict(family=c['src_family'], mode='public' if R['fam'] == 'P' else 'draw', scaling=R['scaling'],
                                    dset='-' if R['fam'] == 'P' else R['dset'], model=c['model'], q=q, label=c['label'], ntrain_arg=c['ntrain'],
                                    sub=sub, d=1000 + d if R['fam'] == 'P' else d, src='fs_run' if c['src_family'] == 'fs' else 'run_b')
                        eff = planted[c['no']]
                        eff = rs.normal(0, 0.01) if eff == 'noise' else eff + ut(q)   # unit-dependent part, its mean over the units is known
                        comp_v = 0.7 + 0.001 * q                                       # every comparator the same value, so shared fits agree
                        for meth, v in ((c['comp'], comp_v), (c['strongest'], comp_v), (c['arm'], comp_v + eff)):
                            rows.append(dict(base, method=meth, f1=v, auc=v))
    df = pd.DataFrame(rows)
    # same unit and method can come from two cells sharing the fits: keep one (as one call of the source would)
    df = df.drop_duplicates(['family', 'scaling', 'dset', 'model', 'q', 'label', 'ntrain_arg', 'sub', 'd', 'method', 'src'])
    # completeness: remove the comparator of one unit of cell 2 in draw 3 of A primary
    drop = (df.dset == 'A20') & (df.scaling == 'source') & (df.model == 'rad-dino') & (df.ntrain_arg == 100) & (df.q == 8) & (df.d == 3) & (df.method == 'rbf_cv')
    assert drop.sum() == 1
    df = df[~drop]
    df['job'] = 'synthetic'
    for i, (k, g) in enumerate(df.groupby(['dset', 'scaling'])):
        g.to_csv(os.path.join(tmp, f'syn_{i}.csv'), index=False)
    parts = read_parts(tmp)
    cells, fam = recount(parts, leads, READINGS)
    c = cells[(cells.reading == 'A primary') & (cells.comparator_role == 'stored lead')].set_index('no')
    assert c.loc[1, 'draws'] == 20 and c.loc[2, 'draws'] == 19, c.draws
    assert abs(c.loc[1, 'mean_difference'] - 0.05) < 1e-12
    assert c.loc[1, 'p_one_sided'] == 2.0 ** -20
    assert c.loc[2, 'p_two_sided'] == 2.0 ** -18          # 19 draws all behind: 2 x 2^-19
    # Holm over four cells: cell 1 p = 2^-20 smallest; cell 3 all zero (p = 1)
    assert abs(c.loc[1, 'p_holm_one_sided'] - 4 * 2.0 ** -20) < 1e-15, c.loc[1, 'p_holm_one_sided']
    assert c.loc[1, 'verdict_or_word'] == 'replicated' and c.loc[2, 'verdict_or_word'] == 'contradicted' and c.loc[3, 'verdict_or_word'] == 'not replicated'
    assert c.loc[3, 'p_one_sided'] == 1.0
    b = cells[(cells.reading == 'B primary') & (cells.comparator_role == 'stored lead')].set_index('no')
    assert set(b.draws) == {7} and b.loc[5, 'p_one_sided'] == 1 / 128 and b.loc[5, 'verdict_or_word'] == 'ahead on new patients (unadjusted)'
    assert abs(b.loc[5, 'p_holm_one_sided'] - 10 / 128) < 1e-15
    assert b.loc[11, 'verdict_or_word'] == 'behind on new patients (unadjusted)' and b.loc[11, 'p_two_sided'] == 2 / 128
    f = fam[(fam.reading == 'B primary')].set_index('version')
    # shares: nine cells at 0.004 / 0.01 = 0.4 plus small unit terms, cell 11 at -0.2; every draw has the same positive mean
    assert f.loc['equal weight per cell', 'entries'] == 10 and f.loc['one entry per distinct arm, label and encoder', 'entries'] == 9
    assert f.loc['equal weight per cell', 'p_one_sided'] == 1 / 128
    assert f.loc['equal weight per cell', 'statement'] == 'the stored leads carry over as a set'
    sh = {c_['no']: (planted[c_['no']] + np.mean([ut(q) for q in c_['qs']])) / 0.01 for c_ in CELLS if c_['fam'] == 'B'}
    exp = np.mean(list(sh.values()))
    assert abs(f.loc['equal weight per cell', 'mean_share'] - exp) < 1e-12, (f.loc['equal weight per cell', 'mean_share'], exp)
    exp9 = np.mean([(sh[5] + sh[6]) / 2] + [v for k, v in sh.items() if k not in (5, 6)])
    assert abs(f.loc['one entry per distinct arm, label and encoder', 'mean_share'] - exp9) < 1e-12
    pp = cells[(cells.reading == 'public primary') & (cells.comparator_role == 'stored lead')].set_index('no')
    assert pp.loc[12, 'draws'] == 100 and pp.loc[12, 'p_one_sided'] == 1 / 200001 and pp.loc[12, 'verdict_or_word'] == 'replicated'
    assert abs(pp.loc[12, 'p_holm_one_sided'] - 2 / 200001) < 1e-18
    # strongest comparator of cell 5 is C7t_alignf, its own Holm family
    s = cells[(cells.reading == 'B primary') & (cells.comparator_role == 'strongest')].set_index('no')
    assert s.loc[5, 'comparator'] == 'C7t_alignf' and s.loc[5, 'family_size'] == 10
    # the comparison with itself agrees everywhere
    cells.to_csv(os.path.join(tmp, 'cells.csv'), index=False)
    fam.to_csv(os.path.join(tmp, 'fam.csv'), index=False)
    bad = compare(cells, fam, [os.path.join(tmp, 'cells.csv'), os.path.join(tmp, 'fam.csv')], {})
    assert sum(bad.values()) == 0 and len(bad) == 12, bad
    # a copy with other column names and two values moved just past the tolerances must give exactly two disagreements
    t = cells.rename(columns={'mean_difference': 'mean', 'p_holm_one_sided': 'holm_p_one_sided', 'comparator_role': 'against'})
    t.loc[0, 'mean'] += 2e-12
    t.loc[1, 'holm_p_one_sided'] += 2e-9
    t.loc[2, 'p_one_sided'] += 5e-10                         # inside the tolerance
    t.to_csv(os.path.join(tmp, 'cells2.csv'), index=False)
    bad = compare(cells, fam, [os.path.join(tmp, 'cells2.csv')], {})
    assert bad[('cells2.csv', 'mean_difference')] == 1 and bad[('cells2.csv', 'p_holm_one_sided')] == 1 and bad[('cells2.csv', 'p_one_sided')] == 0, bad
    shutil.rmtree(tmp)
    print('synthetic parts and compare: ok')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parts')
    ap.add_argument('--census')
    ap.add_argument('--out', default='qrp_recount.csv')
    ap.add_argument('--check', default='', help='comma separated modes of pipeline-check parts, e.g. stored_as_draw,stored')
    ap.add_argument('--compare', nargs='*', default=[])
    ap.add_argument('--map', nargs='*', default=[], help='mine=theirs column names for --compare')
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    leads = read_census(a.census)
    modes = [m for m in a.check.split(',') if m]
    df = read_parts(a.parts, modes)
    cells, fam = recount(df, leads, CHECK_READINGS if modes else READINGS)
    out = pd.concat([cells, fam], ignore_index=True, sort=False)
    out.to_csv(a.out, index=False)
    lead = cells[cells.comparator_role == 'stored lead']
    print(f'wrote {a.out}: {len(cells)} cell rows, {len(fam)} family-test rows')
    for _, r in lead.iterrows():
        print(f"{r.reading:48s} cell {r.no:2d} draws {r.draws:3d}/{r.draws_seen:3d} mean {r.mean_difference:+.5f} p1 {r.p_one_sided:.4g} p2 {r.p_two_sided:.4g} "
              f"holm1 {r.p_holm_one_sided:.4g} holm2 {r.p_holm_two_sided:.4g} {r.verdict_or_word}")
    for _, r in fam.iterrows():
        print(f"{r.reading:48s} family test, {r.version}: draws {r.draws} mean share {r.mean_share:+.4f} p1 {r.p_one_sided:.4g} p2 {r.p_two_sided:.4g}: {r.statement}")
    if a.compare:
        compare(cells, fam, a.compare, dict(x.split('=', 1) for x in a.map))


if __name__ == '__main__':
    main()
