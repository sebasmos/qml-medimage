#!/usr/bin/env python
"""
qrp_aggregate.py -- results/2026-11_candidate_leads_new_data: the tables, by the rules of PREREGISTRATION.md.

  python qrp_aggregate.py                 the production part files -> tables of this folder (run once, when every unit is present)
  python qrp_aggregate.py --stored        the same pooled readings on the STORED part files of the source runs, compared
                                          with the leads of the census (check of the cell definitions; no new data)

Per cell and draw: difference = mean over the units of the cell (qubit counts and training subsamples it is pooled over)
of metric(arm) - metric(comparator).  A draw counts for a cell only if every unit of the cell is present.
Test: paired sign-flip over the draws.  All 2^n sign patterns when n <= 20 (exact); for the public cells (100 splits)
200,000 random patterns, numpy default_rng(0), p = (hits + 1) / (200,001), as aggregate_b01.py of the source.
Holm (step-down) inside a family and reading.

Families and what is stated for them (PREREGISTRATION.md, section 4):
  A (cells 1 to 4, small training sets)   primary reading: 20 patient-disjoint draws; verdict replicated / contradicted / not replicated
  B (10 stored-size cells)                primary reading: 7 patient-disjoint draws; no verdict per cell (Holm cannot be met): one
                                          family test on the share of the stored lead that carries over, and a descriptive word per cell
  public (cells 12 and 13)                100 new splits of the same data; verdict as for family A
Verdict rule: replicated if the mean difference is above 0 and the Holm-adjusted one-sided p is below 0.05; contradicted if
the mean difference is below 0 and the Holm-adjusted two-sided p is below 0.05; otherwise not replicated.
Word per cell (unadjusted): ahead if the mean difference is above 0 and the one-sided p is below 0.05; behind if it is below 0
and the two-sided p is below 0.05; otherwise not separated.
Only aggregates are written (per cell, per cell and draw).
"""
import argparse
import glob
import itertools
import json
import os
from collections import Counter

import numpy as np
import pandas as pd
from scipy import stats as sps

import qrp_common as Q

ALPHA = 0.05
N_MC = 200000
C7M_ONLY = ('lap_cv', 'rbf_med', 'lap_med')
CLASSICAL = ['rbf_cv', 'rbf_scale', 'linear', 'C7_avg', 'C7_cka_select', 'C7_cv_select', 'C7_alignf', 'C7_cvgrid', 'C7t_avg', 'C7t_cka_select', 'C7t_cv_select', 'C7t_alignf',
             'C7m_avg', 'C7m_cka_select', 'C7m_cv_select', 'C7m_alignf', 'lap_cv', 'rbf_med', 'lap_med', 'bar_cvsel', 'gb', 'rf', 'lr', 'lr_full', 'rbf_bal']
FAM_NAME = {'A': 'A (small training sets)', 'B': 'B (stored size)', 'P': 'public'}
UKEY = ['family', 'mode', 'scaling', 'dset', 'model', 'q', 'label', 'ntrain_arg', 'sub', 'd']


# ----------------------------------------------------------------------------- statistics
def signflip(d):
    """(p one-sided for mean(d) > 0, p two-sided, kind)."""
    d = np.asarray(d, float)
    n, obs = len(d), float(np.mean(d)) if len(d) else 0.0
    if n == 0 or np.allclose(d, 0):
        return 1.0, 1.0, 'no difference'
    if n <= 20:
        null = np.zeros(1)                                  # the means of all 2^n sign patterns, built one draw at a time
        for x in d:
            null = np.concatenate([null + x, null - x])
        null = null / n
        return float(np.mean(null >= obs - 1e-12)), float(np.mean(np.abs(null) >= abs(obs) - 1e-12)), 'exact'
    rng = np.random.default_rng(0)
    ge = two = tot = 0
    for _ in range(N_MC // 20000):
        null = (rng.choice([-1.0, 1.0], size=(20000, n)) * d[None, :]).mean(axis=1)
        ge += int((null >= obs - 1e-12).sum())
        two += int((np.abs(null) >= abs(obs) - 1e-12).sum())
        tot += 20000
    return (ge + 1) / (tot + 1), (two + 1) / (tot + 1), f'{N_MC} random sign patterns'


def smallest_p(n):
    """Smallest one-sided and two-sided p of the test with n draws."""
    return (0.5 ** n, 2 * 0.5 ** n) if n <= 20 else (1.0 / (N_MC + 1), 1.0 / (N_MC + 1))


def chance_level(n):
    """Probability, with no true difference and no ties, that the word of a cell reads ahead (one-sided p below 0.05) or behind
    (two-sided p below 0.05 with the arm behind): the largest attainable levels below 0.05."""
    if n > 20:
        return ALPHA, ALPHA / 2
    k1 = int(np.ceil(ALPHA * 2 ** n)) - 1                 # largest k with k / 2^n < 0.05
    k2 = int(np.ceil(ALPHA * 2 ** n / 2)) - 1             # largest k with 2 k / 2^n < 0.05
    return max(k1, 0) / 2 ** n, max(k2, 0) / 2 ** n


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p, kind='stable')
    m = len(p)
    adj, run = np.empty(m), 0.0
    for i, k in enumerate(o):
        run = max(run, (m - i) * p[k])
        adj[k] = min(1.0, run)
    return adj


def boot90(d):
    d = np.asarray(d, float)
    if len(d) < 2:
        return float('nan'), float('nan')
    m = np.random.default_rng(0).choice(d, size=(10000, len(d)), replace=True).mean(axis=1)
    return float(np.percentile(m, 5)), float(np.percentile(m, 95))


def tint(d, level):
    d = np.asarray(d, float)
    if len(d) < 2:
        return float('nan'), float('nan')
    h = sps.t.ppf(0.5 + level / 2, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return float(d.mean() - h), float(d.mean() + h)


def word(mean, p1, p2, what='patients'):
    if not np.isfinite(p1):
        return 'not tested'
    if mean > 0 and p1 < ALPHA:
        return f'ahead on new {what} (unadjusted)'
    if mean < 0 and p2 < ALPHA:
        return f'behind on new {what} (unadjusted)'
    return 'not separated'


def test_block(d, what='patients'):
    d = np.asarray(d, float)
    p1, p2, kind = signflip(d) if len(d) else (float('nan'), float('nan'), 'no draw')
    lo, hi = boot90(d)
    t9l, t9h = tint(d, 0.90)
    tl, th = tint(d, 0.95)
    mean = float(d.mean()) if len(d) else float('nan')
    return {'n_draws': int(len(d)), 'mean_difference': mean, 'boot90_lo': lo, 'boot90_hi': hi, 't90_lo': t9l, 't90_hi': t9h, 't95_lo': tl, 't95_hi': th,
            'draws_ahead': int((d > 1e-12).sum()), 'draws_tied': int((np.abs(d) <= 1e-12).sum()), 'draws_behind': int((d < -1e-12).sum()),
            'p_one_sided': p1, 'p_two_sided': p2, 'p_kind': kind, 'word': word(mean, p1, p2, what)}


def src_of(cell, method):
    if cell['family'] == 'fs':
        return 'fs_run'
    return 'run_c7m' if (method.startswith('C7m_') or method in C7M_ONLY) else 'run_b'


# ----------------------------------------------------------------------------- loading
def load_prod(parts):
    fs = [f for f in sorted(glob.glob(os.path.join(parts, '*.csv'))) if not os.path.basename(f).startswith('chk_')]
    df = pd.concat([pd.read_csv(f, dtype={'dset': str}, keep_default_na=True, na_values=[]) for f in fs], ignore_index=True)
    df['dset'] = df['dset'].fillna('-').astype(str)
    return df[df['mode'].isin(['draw', 'public'])], len(fs)


def load_stored():
    """The stored part files of the source runs in the columns of the production files (draw set 'stored', scaling source)."""
    out = []
    for c in Q.CELLS:
        lab = c['label'].replace(' ', '_')
        if c['family'] == 'fs':
            s = pd.read_csv(os.path.join(Q.FSL, 'per_seed.csv'))
            s = s[(s.model == 'rad-dino') & (s.q.astype(str) == '128') & (s.shots == 0) & (s.seed < 10)]
            out.append(pd.DataFrame({'family': 'fs', 'model': 'rad-dino', 'q': 128, 'label': 'insurance', 'ntrain_arg': 0, 'sub': 0, 'd': s.seed.values, 'src': 'fs_run', 'method': s.arm.values,
                                     'f1': s.test_f1.values, 'auc': s.test_auc.values, 'picks': '', 'detail': ''}))
            continue
        seeds = range(100) if c['family'] == 'pub' else range(20)
        folder = 'parts_b01' if c['family'] == 'pub' else ('parts_b02' if c['qs'][0] >= 64 else 'parts_b')
        for q in c['qs']:
            for sub in c['subs']:
                for s in seeds:
                    f = os.path.join(Q.SRC, folder, f"res_{c['model']}_q{q}_{lab}_none_n{c['ntrain']}_d{sub}_s{s}.csv")
                    if not os.path.exists(f):
                        continue
                    t = pd.read_csv(f)
                    out.append(pd.DataFrame({'family': c['family'], 'model': c['model'], 'q': q, 'label': c['label'], 'ntrain_arg': c['ntrain'], 'sub': sub, 'd': s, 'src': 'run_b', 'method': t.method.values,
                                             'f1': t.f1.values, 'auc': t.auc.values, 'picks': '', 'detail': t.detail.fillna('').astype(str).values}))
    df = pd.concat(out, ignore_index=True).drop_duplicates(['family', 'model', 'q', 'label', 'ntrain_arg', 'sub', 'd', 'src', 'method'])
    df['scaling'], df['mode'], df['dset'] = 'source', 'stored', 'stored'
    return df


# ----------------------------------------------------------------------------- per cell
def cell_units(df, c, dset, scaling):
    return df[(df.family == c['family']) & (df.model == c['model']) & (df.label == c['label']) & (df.ntrain_arg == c['ntrain']) & df['sub'].isin(c['subs']) & df.q.isin(c['qs'])
              & (df.scaling == scaling) & (df.dset == dset)]


def per_draw(g, c, a, b):
    """From the unit rows g of a cell: DataFrame indexed by draw with arm, comparator and difference (means over the units of
    the cell; complete draws only), and the number of draws with a missing unit."""
    ga = g[(g.method == a) & (g.src == src_of(c, a))].set_index(['d', 'q', 'sub'])[c['metric']]
    gb = g[(g.method == b) & (g.src == src_of(c, b))].set_index(['d', 'q', 'sub'])[c['metric']]
    assert ga.index.is_unique and gb.index.is_unique, (c['no'], a, b)
    t = pd.DataFrame({'arm': ga, 'comp': gb}).dropna()
    n_units = len(c['qs']) * len(c['subs'])
    cnt = t.groupby(level='d').size()
    keep = cnt[cnt == n_units].index
    t = t[t.index.get_level_values('d').isin(keep)].groupby(level='d').mean()
    t['diff'] = t['arm'] - t['comp']
    return t.sort_index(), int((cnt != n_units).sum())


def picks_of(g, c, method):
    r = g[(g.method == method) & (g.src == src_of(c, method))]
    out = {}
    for _, x in r.iterrows():
        out[(int(x['d']), int(x['q']), int(x['sub']))] = json.loads(x['picks']) if isinstance(x['picks'], str) and x['picks'] else None
    return out


def band_of(c, blk):
    band, kind, source = Q.BANDS[(c['family'], c['metric'])]
    lo, hi = (blk['boot90_lo'], blk['boot90_hi']) if kind == 'boot90' else (blk['t90_lo'], blk['t90_hi'])
    inside = lambda b: 'no interval' if not np.isfinite(lo) else ('yes' if max(abs(lo), abs(hi)) <= b else 'no')
    return {'equivalence_band': band if band is not None else np.nan, 'equivalence_band_source': source, 'interval_for_the_band': '90 percent bootstrap' if kind == 'boot90' else '90 percent Student t',
            'interval_inside_the_band': inside(band) if band is not None else 'no band defined', 'interval_inside_0.01': inside(0.01), 'interval_inside_0.02': inside(0.02)}


def one_reading(df, cells, name, fam, dset, scaling, role, shares_by_draw=None):
    """Rows of one reading: per cell (tests, Holm inside the family), per cell and draw, picks, other classical arms, family test."""
    dkey = '-' if dset == 'P' else dset
    what = 'splits' if fam == 'P' else 'patients'
    fc = [c for c in cells if c['fam'] == fam]
    rows, pd_rows, pk_rows, oc_rows, shares = [], [], [], [], {}
    for c in fc:
        g = cell_units(df, c, dkey, scaling)
        t, incomplete = per_draw(g, c, c['arm'], c['comp'])
        ts, _ = per_draw(g, c, c['arm'], c['strongest'])
        blk, bs = test_block(t['diff'].values, what), test_block(ts['diff'].values, what)
        r = {'no': c['no'], 'cell_key': c['cell_key'], 'reading': name, 'role': role, 'family': FAM_NAME[fam], 'draw_set': dset, 'scaling': scaling,
             'label': c['label'] if fam != 'P' else 'DYRK1A activity (ChEMBL)', 'encoder': c['model'] if fam != 'P' else 'none (descriptors)', 'cell': c['census_cell'], 'metric': c['metric'],
             'arm': c['arm'], 'comparator': c['comp'], 'strongest_comparator': c['strongest'], 'pooled_over_q': ' '.join(str(q) for q in c['qs']),
             'training_subsamples': ' '.join(str(s) for s in c['subs']), 'labelled_training_rows': c['ntrain'] if c['ntrain'] else 'all',
             'related_cells': ' '.join(str(x) for x in Q.RELATED[c['no']]), 'draws_with_missing_units': incomplete,
             'arm_mean': float(t.arm.mean()) if len(t) else np.nan, 'comparator_mean': float(t.comp.mean()) if len(t) else np.nan, **blk,
             'stored_lead': c['stored_lead'], 'stored_seeds': c['stored_seeds'], 'stored_p_holm': c['stored_p_holm'], 'stored_family_size': c['stored_family_size'],
             'share_of_stored_lead': blk['mean_difference'] / c['stored_lead'] if len(t) else np.nan, **band_of(c, blk),
             'strongest_comparator_mean': float(ts.comp.mean()) if len(ts) else np.nan, **{f'{k}_strongest': v for k, v in bs.items()},
             'stored_difference_against_strongest': c['stored_difference_against_strongest']}
        shares[c['no']] = (t['diff'] / c['stored_lead'])
        # ---- per cell and draw
        arm_p, cmp_p = picks_of(g, c, c['arm']), picks_of(g, c, c['comp'])
        ga = g[(g.method == c['arm']) & (g.src == src_of(c, c['arm']))]
        for d in t.index:
            x = {'no': c['no'], 'cell_key': c['cell_key'], 'reading': name, 'draw_set': dset, 'scaling': scaling, 'draw': int(d), 'units': len(c['qs']) * len(c['subs']), 'metric': c['metric'],
                 'arm': c['arm'], 'comparator': c['comp'], 'strongest_comparator': c['strongest'], 'arm_score': float(t.arm[d]), 'comparator_score': float(t.comp[d]), 'difference': float(t['diff'][d]),
                 'share_of_stored_lead': float(t['diff'][d] / c['stored_lead']),
                 'strongest_comparator_score': float(ts.comp[d]) if d in ts.index else np.nan, 'difference_against_strongest': float(ts['diff'][d]) if d in ts.index else np.nan}
            gd = ga[ga.d == d]
            if 'n_train' in gd.columns and len(gd):
                x['labelled_training_rows'] = float(gd['n_train'].mean())
                x['test_rows'] = float(gd['n_test'].mean())
                x['test_share_of_class_1'] = float((gd['test_pos'] / gd['n_test']).mean())
            if shares_by_draw is not None:
                k = (dset, int(d), c['label'])
                if k in shares_by_draw:
                    x['training_block_rows'], x['training_block_share_of_class_1'] = shares_by_draw[k]
            for nm, pk in (('arm', arm_p), ('comparator', cmp_p)):
                recs = [(q, s, pk.get((d, q, s))) for q in c['qs'] for s in c['subs']]
                if any(p for _, _, p in recs):
                    x[f'{nm}_pick_or_quantum_weight_by_unit'] = '; '.join(
                        f"q{q}{'' if len(c['subs']) == 1 else f' sub{s}'}: " + ('' if p is None else p['selected'] if 'selected' in p else repr(p['weight_on_quantum_members'])) for q, s, p in recs)
                    if nm == 'arm':
                        wq = [p['weight_on_quantum_members'] for _, _, p in recs if p and 'weight_on_quantum_members' in p]
                        sq = [p['selected_is_quantum'] for _, _, p in recs if p and 'selected' in p]
                        if wq:
                            x['arm_weight_on_quantum_members_mean'] = float(np.mean(wq))
                            x['arm_fits_with_a_quantum_member'] = int(sum(w > 0 for w in wq))
                        if sq:
                            x['arm_fits_with_a_quantum_member'] = int(sum(sq))
            pd_rows.append(x)
        # ---- picks and weights of the arm over all fits of the cell
        ok = set(t.index)
        recs = [p for (d, q, s), p in arm_p.items() if p and d in ok]
        pk = {'no': c['no'], 'cell_key': c['cell_key'], 'reading': name, 'draw_set': dset, 'scaling': scaling, 'arm': c['arm'], 'fits': len(recs)}
        if recs and 'selected' in recs[0]:
            cnt = Counter(p['selected'] for p in recs)
            pk.update({'rule': recs[0]['rule'], 'fits_with_a_quantum_member': int(sum(p['selected_is_quantum'] for p in recs)), 'picks': '; '.join(f'{k}: {v}' for k, v in cnt.most_common())})
        elif recs:
            w = np.array([p['weight_on_quantum_members'] for p in recs])
            pk.update({'rule': recs[0]['rule'], 'fits_with_a_quantum_member': int((w > 0).sum()), 'fits_with_quantum_weight_above_0.02': int((w > 0.02).sum()),
                       'weight_on_quantum_members_mean': float(w.mean()), 'weight_on_quantum_members_min': float(w.min()), 'weight_on_quantum_members_max': float(w.max()),
                       'picks': 'mean weight by member: ' + '; '.join(f"{n}: {np.mean([p['weights'][n] for p in recs]):.6f}" for n in recs[0]['weights'])})
        else:
            single = c['arm'] in ('fid_cv', 'q_exact')
            pk.update({'rule': 'one kernel, no selection among members' if single else 'not recorded'})
            if c['arm'] == 'q_exact':
                pk['fits'] = int(len(t) * len(c['qs']) * len(c['subs']))
            if c['arm'] == 'fid_cv':
                det = [json.loads(x) for x in g[(g.method == 'fid_cv') & (g.src == 'run_b') & g.d.isin(t.index)]['detail'] if isinstance(x, str) and x]
                pk['picks'] = 'angle scale chosen by CV: ' + '; '.join(f'{k:.6g}: {v}' for k, v in Counter(float(x['beta_cv']) for x in det).most_common())
                pk['fits'] = len(det)
            if single:
                pk['fits_with_a_quantum_member'] = pk['fits']
        r['arm_fits'], r['arm_fits_with_a_quantum_member'] = pk.get('fits'), pk.get('fits_with_a_quantum_member', np.nan)
        pk_rows.append(pk)
        rows.append(r)
        # ---- the arm against every classical arm that the source run of the cell emits (descriptive, unadjusted)
        have = set(g.method.unique())
        for b in CLASSICAL:
            if b not in have:
                continue
            tb, _ = per_draw(g, c, c['arm'], b)
            if not len(tb):
                continue
            ob = test_block(tb['diff'].values, what)
            oc_rows.append({'no': c['no'], 'cell_key': c['cell_key'], 'reading': name, 'draw_set': dset, 'scaling': scaling, 'metric': c['metric'], 'arm': c['arm'], 'classical_arm': b,
                            'role': 'comparator of the stored lead' if b == c['comp'] else 'strongest comparator of the cell (census)' if b == c['strongest'] else 'other classical arm of the source run',
                            'arm_mean': float(tb.arm.mean()), 'classical_mean': float(tb.comp.mean()),
                            **{k: ob[k] for k in ('n_draws', 'mean_difference', 't95_lo', 't95_hi', 'draws_ahead', 'draws_tied', 'draws_behind', 'p_one_sided', 'p_two_sided', 'p_kind', 'word')}})
    t = pd.DataFrame(rows)
    # ---- Holm inside the family and reading, for the comparator of the lead and for the strongest comparator
    for suf in ('', '_strongest'):
        ok = t['p_one_sided' + suf].notna() & (t['n_draws' + suf] > 0)
        t['p_holm_one_sided' + suf], t['p_holm_two_sided' + suf] = np.nan, np.nan
        if ok.any():
            t.loc[ok, 'p_holm_one_sided' + suf] = holm(t.loc[ok, 'p_one_sided' + suf].values)
            t.loc[ok, 'p_holm_two_sided' + suf] = holm(t.loc[ok, 'p_two_sided' + suf].values)
    m = int((t.n_draws > 0).sum())
    t['family_size'] = m
    s1 = min([smallest_p(int(n))[0] for n in t.n_draws if n > 0], default=1.0)
    s2 = min([smallest_p(int(n))[1] for n in t.n_draws if n > 0], default=1.0)
    t['smallest_reachable_p_holm_one_sided'], t['smallest_reachable_p_holm_two_sided'] = min(1.0, m * s1), min(1.0, m * s2)
    t['rule_can_return_replicated'] = 'yes' if m * s1 < ALPHA else 'no'
    t['rule_can_return_contradicted'] = 'yes' if m * s2 < ALPHA else 'no'

    def rule(md, p1, p2):
        if not np.isfinite(p1):
            return 'not tested'
        return 'replicated' if (md > 0 and p1 < ALPHA) else 'contradicted' if (md < 0 and p2 < ALPHA) else 'not replicated'

    by_rule = [rule(r.mean_difference, r.p_holm_one_sided, r.p_holm_two_sided) for r in t.itertuples()]
    by_rule_s = [rule(r.mean_difference_strongest, r.p_holm_one_sided_strongest, r.p_holm_two_sided_strongest) for r in t.itertuples()]
    # a verdict is given where the preregistration gives one: families A and public on their own draws (20 disjoint draws, 100 splits)
    gives_verdict = (fam == 'A' and dset == 'A20') or fam == 'P'
    t['verdict'] = by_rule if gives_verdict else 'no verdict for single cells of this reading'
    t['verdict_against_strongest'] = by_rule_s if gives_verdict else 'no verdict for single cells of this reading'
    t['by_the_holm_rule_no_verdict'] = by_rule                 # what the Holm rule returns in this reading (for family B it cannot return replicated with 7 draws)
    t['standing_two_sided_holm'] = ['ahead' if (r.mean_difference > 0 and r.p_holm_two_sided < ALPHA) else 'behind' if (r.mean_difference < 0 and r.p_holm_two_sided < ALPHA) else 'tie'
                                    for r in t.itertuples()]
    lv1, lv2 = chance_level(int(t.n_draws.max())) if m else (np.nan, np.nan)
    t['cells_expected_ahead_by_chance'], t['cells_expected_behind_by_chance'] = m * lv1, m * lv2
    # ---- family test: share of the stored lead that carries over (PREREGISTRATION.md, section 4, family B)
    fam_rows = []
    if fam == 'B' and m:
        S = pd.DataFrame(shares).dropna()                                       # draws x cells, complete draws of every cell
        entries = {}
        for c in fc:
            entries.setdefault((c['arm'], c['label'], c['model']), []).append(c['no'])
        for wname, cols in (('equal weight per cell', [[n] for n in S.columns]), ('one entry per distinct arm, label and encoder', list(entries.values()))):
            v = np.mean([S[grp].mean(axis=1).values for grp in cols], axis=0) if len(S) else np.array([])
            p1, p2, kind = signflip(v) if len(v) else (np.nan, np.nan, 'no draw')
            bl, bh = boot90(v)
            tl, th = tint(v, 0.95)
            mean = float(v.mean()) if len(v) else np.nan
            fam_rows.append({'reading': name, 'role': role, 'draw_set': dset, 'scaling': scaling, 'weighting': wname, 'entries': len(cols), 'cells': int(S.shape[1]), 'draws': int(len(v)),
                             'mean_share_of_stored_lead': mean, 't95_lo': tl, 't95_hi': th, 'boot90_lo': bl, 'boot90_hi': bh, 'share_by_draw': ' '.join(f'{x:+.4f}' for x in v),
                             'draws_with_a_share_above_0': int((v > 0).sum()), 'p_one_sided': p1, 'p_two_sided': p2, 'p_kind': kind,
                             'smallest_reachable_p_one_sided': smallest_p(len(v))[0] if len(v) else np.nan,
                             'statement': ('the stored leads carry over as a set' if (mean > 0 and p1 < ALPHA) else 'the stored leads are reversed as a set' if (mean < 0 and p2 < ALPHA)
                                           else 'not shown that the stored leads carry over') if len(v) else 'not tested'})
    return t, pd.DataFrame(pd_rows), pd.DataFrame(pk_rows), pd.DataFrame(oc_rows), pd.DataFrame(fam_rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parts', default=os.path.join(Q.WORK, 'parts'))
    ap.add_argument('--out', default=Q.HERE)
    ap.add_argument('--stored', action='store_true')
    a = ap.parse_args()
    pd.set_option('display.width', 320); pd.set_option('display.max_columns', 60); pd.set_option('display.max_colwidth', 50)
    cells = Q.census_cells()
    if a.stored:
        df = load_stored()
        t = pd.concat([one_reading(df, cells, 'stored part files', fam, 'stored', 'source', 'check')[0] for fam in ('A', 'B', 'P')], ignore_index=True).sort_values('no')
        t = t[['no', 'cell_key', 'metric', 'arm', 'comparator', 'strongest_comparator', 'n_draws', 'mean_difference', 'stored_lead', 'stored_seeds', 'mean_difference_strongest',
               'stored_difference_against_strongest', 'p_two_sided', 'p_one_sided', 'stored_p_holm', 'stored_family_size']].copy()
        t = t.rename(columns={'n_draws': 'seeds_read_here', 'mean_difference': 'lead_recomputed_here', 'mean_difference_strongest': 'difference_against_strongest_recomputed_here',
                              'p_two_sided': 'p_two_sided_unadjusted_here', 'p_one_sided': 'p_one_sided_unadjusted_here'})
        t['abs_difference_lead'] = (t.lead_recomputed_here - t.stored_lead).abs()
        t['abs_difference_against_strongest'] = (t.difference_against_strongest_recomputed_here - t.stored_difference_against_strongest).abs()
        t['seeds_equal'] = t.seeds_read_here == t.stored_seeds
        t.to_csv(os.path.join(a.out, 'qrp_aggregator_check.csv'), index=False)
        print(t.drop(columns=['cell_key']).to_string(index=False))
        return
    df, n_files = load_prod(a.parts)
    counts = json.load(open(os.path.join(a.out, 'qrp_pool_counts.json')))
    shares_by_draw = {(r['draw_set'], int(r['draw']), r['label']): (int(r['training_rows']), r['training_positives'] / r['training_rows']) for r in counts['per_draw_and_label']}
    T, PD_, PK, OC, FT = [], [], [], [], []
    for name, fam, dset, scaling, role in Q.READINGS:
        t, pdr, pk, oc, ft = one_reading(df, cells, name, fam, dset, scaling, role, shares_by_draw)
        T.append(t); PD_.append(pdr); PK.append(pk); OC.append(oc); FT.append(ft)
    cells_t, per_cell_draw, picks, other, famtest = (pd.concat([x for x in L if len(x)], ignore_index=True) for L in (T, PD_, PK, OC, FT))
    cells_t.to_csv(os.path.join(a.out, 'qrp_cells.csv'), index=False)
    per_cell_draw.to_csv(os.path.join(a.out, 'qrp_per_cell_draw.csv'), index=False)
    picks.to_csv(os.path.join(a.out, 'qrp_picks_summary.csv'), index=False)
    other.to_csv(os.path.join(a.out, 'qrp_other_comparators.csv'), index=False)
    famtest.to_csv(os.path.join(a.out, 'qrp_family_test.csv'), index=False)
    units = df.drop_duplicates(UKEY)
    expected = sum(1 for _ in open(os.path.join(Q.WORK, 'units_prod.tsv')) if _.strip()) if os.path.exists(os.path.join(Q.WORK, 'units_prod.tsv')) else None
    summ = {'part_files': n_files, 'units': int(len(units)), 'units_in_the_unit_list': expected,
            'units_by_draw_set_scaling_and_family': {f'{k[0]}|{k[1]}|{k[2]}': int(v) for k, v in units.groupby(['dset', 'scaling', 'family']).size().items()},
            'unit_wall_seconds_total': float(units.wall_s.sum()), 'cpus_per_job': 4, 'cpu_hours_of_the_units': float(units.wall_s.sum() * 4 / 3600),
            'code_commits_of_the_units': sorted(str(x) for x in df.commit.unique()), 'nodes': int(df.host.nunique()),
            'verdicts_primary': {name: {k: int(v) for k, v in cells_t[cells_t.reading == name].verdict.value_counts().items()} for name, _, _, _, role in Q.READINGS if role == 'primary'}}
    json.dump(summ, open(os.path.join(a.out, 'qrp_summary.json'), 'w'), indent=1)
    show = ['no', 'reading', 'metric', 'arm', 'comparator', 'n_draws', 'mean_difference', 'share_of_stored_lead', 't95_lo', 't95_hi', 'draws_ahead', 'draws_behind', 'p_one_sided', 'p_holm_one_sided', 'word', 'verdict']
    print(cells_t[show].to_string(index=False))
    print(famtest.drop(columns=['share_by_draw']).to_string(index=False))
    print(json.dumps(summ, indent=1))


if __name__ == '__main__':
    main()
