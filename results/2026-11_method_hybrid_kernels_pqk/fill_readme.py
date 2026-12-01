#!/usr/bin/env python
"""fill_readme.py -- fills the numbers of the version 3 README sections from the CSV files, so that no cited number is typed by hand.

  python fill_readme.py readme_v3_template.md > readme_v3_filled.md

Macros in the template (everything else is copied):
  [[csv|col=value;col=value;...|fmt]]   csv in b, c1, c2, c2c, c3, c12, p2, ent (b_contrasts.csv, c1_contrasts.csv, c2_contrasts.csv, c2c_contrasts.csv, c3_contrasts.csv, p2_contrasts.csv, ent_comparison.csv);
      the filter must select exactly one row per encoder (MedSigLIP first, then RAD-DINO); fmt:
        d      mean difference            '+0.0010 and +0.0005'
        dci    with 90 percent interval   '+0.0010 (+0.0000 to +0.0020) and +0.0005 (-0.0006 to +0.0015)'
        mag    magnitude of the difference '0.0010 and 0.0005'
        w      wins                       '13 and 12 of 20 seeds'
        p      exact sign-flip p          '0.1222 and 0.4899'
        holm   Holm-adjusted p            '1.000 and 1.000'
        lv     the two compared levels (ent only, per-cell rows)   '0.7350 against 0.7488 and ...'
  [[conc|q=128;kernel=fid_b1]]   share of off-diagonal training-Gram entries below 1e-3 in percent, MedSigLIP and RAD-DINO (parts_b)
  [[offm|q=256;kernel=fid_rule]] mean off-diagonal entry
  [[edge|name]]                  grid-edge shares computed from parts_b (names below)
  [[tgain|regime|a|b]]           tuned minus untuned counterpart, AUC, per encoder (parts_b)
  [[plant|planted|method|flip]], [[headroom|planted|method|flip]]   mean AUC in the planted-signal runs and the share of the headroom of the tuned RBF that the planted kernel closes (parts_b)
  [[hcorr|row|col]], [[hcorr3]]  correlation across experiments of the per-seed RAD-DINO effect (h2_corr.csv)
  [[esd|method]]                 per-seed standard deviation of the difference to the tuned RBF in the entangling run
  [[overlap|mean|min|max]]       patient overlap between seed files (patient_overlap.txt)
  [[e1pick|regime|changed|new_edge]]  shares of E1 runs whose pick changed / sits at the new smallest scale (parts_ext)
Aggregates only (PhysioNet DUA).
"""
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = ['medsiglip-448-v2', 'rad-dino']
CSV = {'b': 'b_contrasts.csv', 'c1': 'c1_contrasts.csv', 'c2': 'c2_contrasts.csv', 'c3': 'c3_contrasts.csv', 'p2': 'p2_contrasts.csv', 'ent': 'ent_comparison.csv', 'c2c': 'c2c_contrasts.csv', 'c12': 'c12_contrasts.csv', 'h2': 'h2_contrasts.csv', 'e1': 'e1_contrasts.csv', 'p1': 'p1_contrasts.csv', 'e2': 'e2_contrasts.csv', 'fam': 'fam_comparison.csv', 'xgb': 'xgb_contrasts.csv'}
_cache = {}


def table(name):
    if name not in _cache:
        d = pd.read_csv(os.path.join(HERE, CSV[name]))
        for c in ('q', 'ntrain', 'flip'):
            if c in d.columns:
                d[c] = d[c].astype(str)
        _cache[name] = d
    return _cache[name]


def rows(name, filt):
    d = table(name)
    for kv in filt.split(';'):
        k, v = kv.split('=', 1)
        d = d[d[k.strip()].astype(str) == v.strip()]
    out = []
    for m in MODELS:
        r = d[d.model == m]
        if len(r) != 1:
            raise SystemExit(f'macro [[{name}|{filt}]]: {len(r)} rows for {m} (need exactly 1)')
        out.append(r.iloc[0])
    return out


def sg(x):
    return f'{x:+.4f}'


def fmt_rows(rs, fmt):
    if fmt == 'd':
        return ' / '.join(sg(r.mean_delta) for r in rs)
    if fmt == 'dci':
        return ' / '.join(f'{sg(r.mean_delta)} ({sg(r.lo90)} to {sg(r.hi90)})' for r in rs)
    if fmt == 'mag':
        return ' / '.join(f'{abs(r.mean_delta):.4f}' for r in rs)
    if fmt == 'w':
        n = int(rs[0].n_seeds)
        return ' / '.join(str(int(r.wins)) for r in rs) + f' of {n} seeds'
    if fmt == 'p':
        return ' / '.join('<0.0001' if r.p < 0.0001 else f'{r.p:.4f}' for r in rs)
    if fmt == 'holm':
        return ' / '.join(f'{r.p_holm:.3f}' for r in rs)
    if fmt == 'holmall':
        return ' / '.join(f'{r.p_holm_all:.3f}' for r in rs)
    if fmt == 'holml':
        return ' / '.join(f'{r.p_holm_labels:.3f}' for r in rs)
    if fmt == 'lv':
        return ' / '.join(f'{r.mean_method:.4f} against {r.mean_vs:.4f}' for r in rs)
    raise SystemExit(f'unknown format {fmt}')


_parts = {}


def parts():
    if 'geo' not in _parts:
        g = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(HERE, 'parts_b', 'geo_*.csv')))], ignore_index=True)
        g['label'] = g.label.astype(str)
        _parts['geo'] = g[(g.label == 'insurance') & (g.planted == 'none') & (g.ntrain >= 1800)]
        r = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(HERE, 'parts_b', 'res_*.csv')))], ignore_index=True)
        r['label'] = r.label.astype(str)
        _parts['res'] = r[(r.label == 'insurance') & (r.planted == 'none') & (r.ntrain >= 1800)]
    return _parts


def conc(filt, col):
    kv = dict(x.split('=') for x in filt.split(';'))
    g = parts()['geo']
    out = []
    for m in MODELS:
        d = g[(g.model == m) & (g.q == int(kv['q'])) & (g.kernel == kv['kernel'])]
        if not len(d):
            raise SystemExit(f'no geometry rows for {filt} {m}')
        out.append(d[col].mean())
    return out


def edge(name):
    res = parts()['res']

    def det(s):
        try:
            return json.loads(s)
        except Exception:
            return {}
    small, large = res[res.q <= 12], res[res.q >= 64]
    if name == 'fid_cv_smallest_small':
        d = small[small.method == 'fid_cv']
        return f"{100 * np.mean([det(s).get('beta_cv') <= 0.125 + 1e-9 for s in d.detail]):.0f}"
    if name == 'fid_cv_smallest_large':
        d = large[large.method == 'fid_cv']
        return f"{100 * np.mean([det(s).get('beta_cv') <= 0.03125 + 1e-9 for s in d.detail]):.0f}"
    if name == 'pqk_cv_scale_small':
        d = small[small.method == 'pqk_cv']
        return f"{100 * np.mean([det(s)['pqk_cv'][0] <= 0.125 + 1e-9 for s in d.detail]):.0f}"
    if name == 'pqk_cv_scale_large':
        d = large[large.method == 'pqk_cv']
        return f"{100 * np.mean([det(s)['pqk_cv'][0] <= 0.03125 + 1e-9 for s in d.detail]):.0f}"
    if name == 'pqk_cv_smallest_small':
        d = small[small.method == 'pqk_cv']
        return f"{100 * np.mean([det(s)['pqk_cv'][1] <= 0.0625 + 1e-9 for s in d.detail]):.0f}"
    if name == 'pqk_cv_smallest_large':
        d = large[large.method == 'pqk_cv']
        return f"{100 * np.mean([det(s)['pqk_cv'][1] <= 0.0625 + 1e-9 for s in d.detail]):.0f}"
    if name == 'pqk_cv_largest_large':
        d = large[large.method == 'pqk_cv']
        return f"{100 * np.mean([det(s)['pqk_cv'][1] >= 16.0 - 1e-9 for s in d.detail]):.0f}"
    if name == 'rbf_cv_widest_small':
        d = small[small.method == 'rbf_cv']
        return f"{100 * np.mean([next(iter(det(s))) == 'rbf_g1/256' for s in d.detail]):.0f}"
    if name == 'rbf_cv_widest_large':
        d = large[large.method == 'rbf_cv']
        return f"{100 * np.mean([next(iter(det(s))) == 'rbf_g1/256' for s in d.detail]):.0f}"
    if name == 'rbf_cv_old_widest_small':
        d = small[small.method == 'rbf_cv']
        return f"{100 * np.mean([next(iter(det(s))) == 'rbf_g1/16' for s in d.detail]):.0f}"
    if name == 'lr_full_smallest':
        d = res[res.method == 'lr_full']
        return f"{100 * np.mean([det(s).get('C') <= 1.0001e-5 for s in d.detail]):.0f}"
    if name == 'n_runs_small':
        return str(int((small.method == 'fid_cv').sum()))
    if name == 'n_runs_large':
        return str(int((large.method == 'fid_cv').sum()))
    raise SystemExit(f'unknown edge name {name}')


def select(name, filt):
    d = table(name)
    for kv in filt.split(';'):
        k, v = kv.split('=', 1)
        d = d[d[k.strip()].astype(str) == v.strip()]
    if not len(d):
        raise SystemExit(f'macro on {name}|{filt}: no rows')
    return d


def hyb(filt, stat):
    """summary of the hybrid-set AUC contrasts of one regime against one kind of classical reference (b_contrasts.csv)."""
    kv = dict(x.split('=') for x in filt.split(';'))
    t = table('b')
    h = t[(t.regime == kv['regime']) & (t.metric == 'auc') & t.a.str.startswith(('H7', 'HB'))].copy()
    h['kind'] = np.where(h.b == 'bar_cvsel', 'bar', np.where(h.b.str.startswith('C7t_'), 'C7t', 'C7'))
    g = h[h.kind == kv['kind']]
    if not len(g):
        raise SystemExit(f'no hybrid rows for {filt}')
    if stat == 'n':
        return str(len(g))
    if stat == 'max':
        return f'{g.mean_delta.abs().max():.4f}'
    if stat == 'in005':
        return str(int(((g.lo90 > -0.005) & (g.hi90 < 0.005)).sum()))
    if stat == 'in01':
        return str(int(((g.lo90 > -0.01) & (g.hi90 < 0.01)).sum()))
    if stat == 'minholm':
        return f'{g.p_holm.min():.2f}'
    if stat == 'lo':
        return sg(g.mean_delta.min())
    if stat == 'hi':
        return sg(g.mean_delta.max())
    raise SystemExit(f'unknown hyb stat {stat}')


def cgrid(stat):
    r = parts()['res']
    reg = None
    if '@' in stat:
        stat, reg = stat.split('@')
        r = r[r.q.isin([4, 8, 12] if reg == 'q4-12' else [64, 128, 256])]
    c = r[r.method.isin(['rbf_scale', 'fid_rule', 'fid_cv', 'pqk_rule', 'pqk_cv', 'rbf_cv'])][['model', 'q', 'seed', 'method', 'auc', 'auc_Ccv', 'f1', 'f1_Ccv', 'C_chosen']].dropna()
    c['dA'] = c.auc_Ccv - c.auc
    c['dF'] = c.f1_Ccv - c.f1
    g = c.groupby(['model', 'method'])[['dA', 'dF']].mean()
    if stat == 'max_tuned_auc':
        return f"{g.loc[(slice(None), ['fid_cv', 'pqk_cv', 'pqk_rule', 'rbf_cv']), 'dA'].abs().max():.4f}"
    if stat == 'max_fid_rule_auc':
        return f"{g.loc[(slice(None), 'fid_rule'), 'dA'].abs().max():.4f}"
    if stat == 'max_rbf_scale_auc':
        return f"{g.loc[(slice(None), 'rbf_scale'), 'dA'].abs().max():.4f}"
    if stat == 'max_f1':
        return f"{g['dF'].abs().max():.4f}"
    if stat == 'share_c1':
        return f"{100 * (c.C_chosen == 1.0).mean():.0f}"
    if stat == 'n_runs':
        return str(len(c))
    if stat.startswith('diff_'):                 # diff_fid_cv_q4-12 : fid_cv minus rbf_cv with C tuned
        _, m1, reg = stat.split('_', 2)[0], stat.split('_')[1] + '_' + stat.split('_')[2], stat.split('_')[3]
        qs = [4, 8, 12] if reg == 'q4-12' else [64, 128, 256]
        out = []
        for model in MODELS:
            p = c[(c.model == model) & c.q.isin(qs)].pivot_table(index=['q', 'seed'], columns='method', values='auc_Ccv')
            d = (p[m1] - p['rbf_cv']).groupby('seed').mean()
            out.append(sg(d.mean()))
        return ' / '.join(out)
    raise SystemExit(f'unknown cgrid stat {stat}')


def ent_parts():
    if 'egeo' not in _parts:
        _parts['egeo'] = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(HERE, 'parts_ent', 'geo_*.csv')))], ignore_index=True)
        _parts['eres'] = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(HERE, 'parts_ent', 'res_*.csv')))], ignore_index=True)
    return _parts['egeo'], _parts['eres']


def econ(filt, col, scale=1.0, nd=1):
    kv = dict(x.split('=') for x in filt.split(';'))
    g, _ = ent_parts()
    out = []
    for m in MODELS:
        d = g[(g.model == m) & (g.q == int(kv['q'])) & (g.kernel == kv['kernel'])]
        if not len(d):
            raise SystemExit(f'no entangling geometry rows for {filt} {m}')
        out.append(f'{d[col].mean() * scale:.{nd}f}')
    return ' / '.join(out)


def fgeo(filt):
    """[[fgeo|q=256;kernel=fid_tfi2_b1]]: share of off-diagonal training-Gram entries below 1e-3 in percent, MedSigLIP / RAD-DINO (fam_geo.csv, follow-up F1)"""
    kv = dict(x.split('=') for x in filt.split(';'))
    g = pd.read_csv(os.path.join(HERE, 'fam_geo.csv'))
    out = []
    for m in MODELS:
        d = g[(g.model == m) & (g.q == int(kv['q'])) & (g.kernel == kv['kernel'])]
        if len(d) != 1:
            raise SystemExit(f'fgeo {filt} {m}: {len(d)} rows (need exactly 1)')
        out.append(f"{float(d.iloc[0]['frac_below_1e-3']) * 100.0:.1f}")
    return ' / '.join(out)


def eedge(name, stat):
    _, r = ent_parts()
    late = name.endswith('@late')            # '<method>@late': seeds 10 to 19 only (the batch run after the grid was fixed)
    if late:
        name = name[:-5]
    d = r[r.method == name]
    if late:
        d = d[d.seed >= 10]
    if not len(d):
        raise SystemExit(f'no rows for {name}')
    det = d.detail.map(json.loads)
    if stat == 'n':
        return str(len(d))
    if stat == 'smallest_scale':
        return f"{100 * np.mean([x['beta'] <= 0.0078125 + 1e-9 for x in det]):.0f}"
    if stat == 'smallest_mult':
        return f"{100 * np.mean([x['mult'] <= 0.25 + 1e-9 for x in det]):.0f}"
    if stat == 'largest_mult':
        return f"{100 * np.mean([x['mult'] >= 4.0 - 1e-9 for x in det]):.0f}"
    if stat == 'median_scale':
        return f"{np.median([x['beta'] for x in det]):.3f}"
    raise SystemExit(f'unknown eedge stat {stat}')


def ecurve(name):
    """mean cross-validated AUC of the tuned fidelity kernel at the four smallest angle scales (over all runs with the full grid)."""
    _, r = ent_parts()
    det = r[r.method == name].detail.map(json.loads)
    keys = ['0.0625', '0.03125', '0.015625', '0.007812']      # the driver rounds the scales to six decimals: 1/128 is stored as 0.007812
    vals = []
    for k in keys:
        v = [x['cv_auc'][k] for x in det if k in x['cv_auc']]
        if not v:
            raise SystemExit(f'no CV-AUC at scale {k} for {name}')
        vals.append(f'{np.mean(v):.4f}')
    return ', '.join(vals)


def _ent_diff(name):
    """per encoder: Series seed -> mean over the q cells of auc(name) - auc(rbf_cv) in the entangling run"""
    _, r = ent_parts()
    out = {}
    for mdl in MODELS:
        piv = r[r.model == mdl].pivot_table(index=['q', 'seed'], columns='method', values='auc')
        out[mdl] = (piv[name] - piv['rbf_cv']).dropna().groupby('seed').mean().sort_index()
    return out


def ebatch(name, which):
    """mean difference to the tuned RBF on seeds 0 to 9 ('early') or seeds 10 to 19 ('late'), MedSigLIP / RAD-DINO"""
    d = _ent_diff(name)
    vals = []
    for mdl in MODELS:
        x = d[mdl]
        sel = x[x.index < 10] if which == 'early' else x[x.index >= 10]
        vals.append(sg(sel.mean()))
    return ' / '.join(vals)


def eperm(name):
    """permutation p of the gap between the two seed batches (20000 random splits of the 20 seeds into 10 and 10), MedSigLIP / RAD-DINO"""
    d = _ent_diff(name)
    rng = np.random.RandomState(0)
    out = []
    for mdl in MODELS:
        x = d[mdl].values
        gap = x[10:].mean() - x[:10].mean()
        perm = np.array([x[p[10:]].mean() - x[p[:10]].mean() for p in (rng.permutation(len(x)) for _ in range(20000))])
        out.append(f'{(np.abs(perm) >= abs(gap)).mean():.3f}')
    return ' / '.join(out)


def tgain(regime, a, b):
    """mean over the 20 seeds of the per-seed mean over the q cells of AUC(a) - AUC(b) (main label), MedSigLIP / RAD-DINO"""
    r = parts()['res']
    qs = [4, 8, 12] if regime == 'q 4-12' else [64, 128, 256]
    out = []
    for m in MODELS:
        piv = r[(r.model == m) & r.q.isin(qs)].pivot_table(index=['q', 'seed'], columns='method', values='auc')
        out.append(sg((piv[a] - piv[b]).groupby('seed').mean().mean()))
    return ' / '.join(out)


def _planted_res():
    if 'pres' not in _parts:
        r = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(HERE, 'parts_b', 'res_*.csv')))], ignore_index=True)
        _parts['pres'] = r[r.planted != 'none']
    return _parts['pres']


def _planted_mean(planted, method, flip):
    r = _planted_res()
    out = []
    for m in MODELS:
        d = r[(r.model == m) & (r.planted == planted) & (r.flip == float(flip)) & (r.method == method)]
        if not len(d):
            raise SystemExit(f'no planted rows for {planted} {method} {flip} {m}')
        out.append(d.auc.mean())
    return out


def plant(planted, method, flip):
    return ' / '.join(f'{x:.4f}' for x in _planted_mean(planted, method, flip))


def headroom(planted, method, flip):
    """(AUC of the planted kernel's tuned version - AUC of the tuned RBF) / (1 - AUC of the tuned RBF), in percent"""
    k = _planted_mean(planted, method, flip)
    b = _planted_mean(planted, 'rbf_cv', flip)
    return ' / '.join(f'{100 * (x - y) / (1 - y):.0f}' for x, y in zip(k, b))


def hcorr(row, col):
    c = pd.read_csv(os.path.join(HERE, 'h2_corr.csv'), index_col=0)
    return f'{c.loc[row, col]:.2f}'


def hcorr3():
    c = pd.read_csv(os.path.join(HERE, 'h2_corr.csv'), index_col=0)
    labs = [x for x in c.columns if x.startswith('C3 ')]
    v = c.loc[labs, labs].values
    return f'{(v.sum() - np.trace(v)) / (v.size - len(labs)):.2f}'


def esd(name):
    d = _ent_diff(name)
    return ' / '.join(f'{d[m].std():.3f}' for m in MODELS)


def overlap(stat):
    txt = open(os.path.join(HERE, 'patient_overlap.txt')).read().splitlines()
    row = [ln for ln in txt if ln.startswith('| rad-dino | subject_id')][0].split('|')
    col = {'mean': 5, 'min': 6, 'max': 7}[stat]
    return row[col].strip().rstrip('%')


def e1pick(regime, stat):
    f = sorted(glob.glob(os.path.join(HERE, 'parts_ext', 'res_*.csv')))
    r = pd.concat([pd.read_csv(x) for x in f], ignore_index=True)
    r = r[(r.method == 'pqk_cv_ext') & r.q.isin([4, 8, 12] if regime == 'q 4-12' else [64, 128, 256])]
    out = []
    for m in MODELS:
        d = r[r.model == m].detail.map(json.loads)
        key = 'changed' if stat == 'changed' else 'at_new_edge'
        out.append(f"{100 * np.mean([x[key] for x in d]):.0f}")
    return ' / '.join(out)


def chk(which):
    """the pipeline-check sentences of h2_summary.md / e1_summary.md"""
    import re
    if which == 'h2':
        t = open(os.path.join(HERE, 'h2_summary.md')).read()
        m = re.search(r'(\d+) \(cell, seed, method\) rows in common; largest absolute AUC difference ([0-9.]+), mean ([0-9.]+); rows above 1e-3: (\d+)', t)
        n, mx, k = int(m.group(1)), m.group(2), int(m.group(4))
        return f'{n - k} of {n} values (largest difference {mx}; the {k} exceptions are selections between near-tied candidates, as in H1)'
    if which == 'e1':
        t = open(os.path.join(HERE, 'e1_summary.md')).read()
        m = re.search(r'(\d+) runs in common; the pick \(angle scale, gamma multiplier\) is identical in (\d+) of (\d+); largest absolute test-AUC difference ([0-9.]+), mean ([0-9.]+); runs above 1e-3: (\d+); among the runs with an identical pick: largest ([0-9.]+)', t)
        n, same, mx, k, mxs = int(m.group(1)), int(m.group(2)), m.group(4), int(m.group(6)), m.group(7).rstrip('.')
        pl = 's' if k != 1 else ''
        return f'identical to the stored one in {same} of {n} runs, and the test AUC differs from the stored value by at most {mx} ({k} run{pl} above 0.001; at most {mxs} among the runs with an identical pick)'
    raise SystemExit(f'unknown chk {which}')


HEADERS = {'id': 'Id', 'area': 'Area', 'blind_spot': 'Blind spot', 'why_it_matters': 'Why it matters', 'status': 'Status', 'evidence': 'Evidence', 'next_step': 'What would test it', 'priority': 'Priority',
           'component': 'Component', 'test': 'Test', 'result': 'Result'}


def mdtable(name, cols):
    """a markdown table from a CSV file of the folder (columns in the order given)"""
    d = pd.read_csv(os.path.join(HERE, name)).fillna('')
    cols = cols.split(',')
    out = ['| ' + ' | '.join(HEADERS.get(c, c) for c in cols) + ' |', '|' + '---|' * len(cols)]
    for _, r in d.iterrows():
        out.append('| ' + ' | '.join(str(r[c]).replace('|', '/').replace('\n', ' ') for c in cols) + ' |')
    return '\n' + '\n'.join(out) + '\n'


def _filtered(name, filt):
    d = pd.read_csv(os.path.join(HERE, name))
    for kv in filt.split(';'):
        if not kv:
            continue
        k, v = kv.split('=', 1)
        d = d[d[k.strip()].astype(str) == v.strip()]
    return d


def csvval(name, filt, col, fmt):
    """one value of one row of a CSV file of the folder, formatted ([[csvval|file.csv|col=value;col=value|column|.4f]])"""
    d = _filtered(name, filt)
    if len(d) != 1:
        raise SystemExit(f'csvval {name} {filt}: {len(d)} rows (need exactly 1)')
    return format(d.iloc[0][col], fmt)


def csvagg(name, filt, col, how, fmt):
    """an aggregate of a column over the (filtered) rows of a CSV file: min, max, mean, sum, count, 'n<x' / 'n>x' (rows below / above x) or 'share<x' / 'share>x' ([[csvagg|file.csv|filter|column|max|.4f]])"""
    d = _filtered(name, filt)
    if not len(d):
        raise SystemExit(f'csvagg {name} {filt}: no rows')
    x = d[col]
    if how in ('min', 'max', 'mean', 'sum'):
        v = getattr(x, how)()
    elif how == 'count':
        v = len(d)
    elif how[:2] == 'n<' or how[:2] == 'n>':
        v = int((x < float(how[2:])).sum()) if how[1] == '<' else int((x > float(how[2:])).sum())
    elif how[:6] == 'share<' or how[:6] == 'share>':
        v = float((x < float(how[6:])).mean()) if how[5] == '<' else float((x > float(how[6:])).mean())
    else:
        raise SystemExit(f'unknown aggregate {how}')
    return format(v, fmt)


def verdict(name, heading):
    """the text between ** ** of the first bold line under the heading of a summary file (the verdict of a pre-specified rule applied by an aggregator)"""
    t = open(os.path.join(HERE, name)).read().split('\n')
    i = next(k for k, ln in enumerate(t) if ln.startswith('## ') and heading in ln)
    for ln in t[i + 1:]:
        if '**' in ln:
            a = ln.index('**')
            b = ln.index('**', a + 2)
            return ln[a + 2:b]
    raise SystemExit(f'no verdict under {heading} in {name}')


def render(m):
    parts_ = m.split('|')
    kind = parts_[0]
    if kind == 'ecurve':
        return ecurve(parts_[1])
    if kind == 'verdict':
        return verdict(parts_[1], parts_[2])
    if kind == 'csvval':
        return csvval(parts_[1], parts_[2], parts_[3], parts_[4])
    if kind == 'csvagg':
        return csvagg(parts_[1], parts_[2], parts_[3], parts_[4], parts_[5])
    if kind == 'mdtable':
        return mdtable(parts_[1], parts_[2])
    if kind == 'chk':
        return chk(parts_[1])
    if kind == 'tgain':
        return tgain(parts_[1], parts_[2], parts_[3])
    if kind == 'plant':
        return plant(parts_[1], parts_[2], parts_[3])
    if kind == 'headroom':
        return headroom(parts_[1], parts_[2], parts_[3])
    if kind == 'hcorr':
        return hcorr(parts_[1], parts_[2])
    if kind == 'hcorr3':
        return hcorr3()
    if kind == 'esd':
        return esd(parts_[1])
    if kind == 'overlap':
        return overlap(parts_[1])
    if kind == 'e1pick':
        return e1pick(parts_[1], parts_[2])
    if kind == 'ebatch':
        return ebatch(parts_[1], parts_[2])
    if kind == 'eperm':
        return eperm(parts_[1])
    if kind == 'econc':
        return econ(parts_[1], 'frac_below_1e-3', 100.0, 1)
    if kind == 'elog':
        return econ(parts_[1], 'log10_median_raw', 1.0, 1)
    if kind == 'eedge':
        return eedge(parts_[1], parts_[2])
    if kind == 'fgeo':
        return fgeo(parts_[1])
    if kind == 'hyb':
        return hyb(parts_[1], parts_[2])
    if kind == 'cgrid':
        return cgrid(parts_[1])
    if kind == 'rng':                         # [[rng|csv|filter]]: range of mean differences over all matching rows
        d = select(parts_[1], parts_[2])
        return f'{sg(d.mean_delta.min())} to {sg(d.mean_delta.max())}'
    if kind == 'rngabs':
        d = select(parts_[1], parts_[2])
        return f'{d.mean_delta.abs().min():.4f} to {d.mean_delta.abs().max():.4f}'
    if kind == 'emean':                       # [[emean|csv|filter]]: per encoder, the mean difference over the matching rows and how many of them are positive
        d = select(parts_[1], parts_[2])
        outs = []
        for mdl in MODELS:
            x = d[d.model == mdl]
            outs.append(f'{sg(x.mean_delta.mean())} (positive in {int((x.mean_delta > 0).sum())} of {len(x)})')
        return ' / '.join(outs)
    if kind == 'cntneg':                      # rows with a negative difference
        d = select(parts_[1], parts_[2])
        return f'{int((d.mean_delta < 0).sum())} of {len(d)}'
    if kind == 'cntp05':                      # rows with unadjusted p below 0.05
        d = select(parts_[1], parts_[2])
        return f'{int((d.p < 0.05).sum())} of {len(d)}'
    if kind == 'holmmin':
        d = select(parts_[1], parts_[2])
        return f"{d['p_holm_labels' if 'p_holm_labels' in d.columns else 'p_holm'].min():.2f}"
    if kind == 'cntholm':                     # rows with Holm below 0.05
        d = select(parts_[1], parts_[2])
        return f"{int((d['p_holm_labels' if 'p_holm_labels' in d.columns else 'p_holm'] < 0.05).sum())} of {len(d)}"

    if kind in CSV:
        return fmt_rows(rows(kind, parts_[1]), parts_[2])
    if kind == 'conc':
        v = conc(parts_[1], 'frac_below_1e-3')
        return ' / '.join(f'{100 * x:.1f}' for x in v)
    if kind == 'offm':
        v = conc(parts_[1], 'off_mean')
        return ' / '.join(f'{x:.2f}' for x in v)
    if kind == 'edge':
        return edge(parts_[1])
    raise SystemExit(f'unknown macro {m}')


def main(path, check=False, partial=False):
    text = open(path).read()
    errors = []

    def sub(mm):
        try:
            return render(mm.group(1))
        except (SystemExit, KeyError, FileNotFoundError, ValueError, IndexError, StopIteration) as e:
            errors.append(f'[[{mm.group(1)}]] -> {type(e).__name__}: {e}')
            return 'XXX'
    out = re.sub(r'\[\[(.+?)\]\]', sub, text)
    if check:
        print(f'{len(errors)} unresolved macros of {text.count(chr(91) * 2)}')
        for e in errors:
            print(' ', e[:200])
        return
    if errors and not partial:
        raise SystemExit(f'{len(errors)} unresolved macros; run with --check')
    sys.stdout.write(out)


if __name__ == '__main__':
    main(sys.argv[1], check='--check' in sys.argv, partial='--partial' in sys.argv)
