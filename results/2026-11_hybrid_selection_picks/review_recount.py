#!/usr/bin/env python
"""review_recount.py: independent recount of the picks and weights of the 33 lead cells.

Written by a reviewer who did not open the qhp_*.py scripts, the README or the other tables of this
folder. Inputs: RUNBOOK.md (sections 3, 4, 7, amendment 1; read by the reviewer, not by this script),
the census table lca_lead_status.csv, the part files of the source run (res_*.csv in parts_b,
parts_b02, parts_b01, and the comparator folders parts_c12, parts_c7m, parts_b01b_c12, which decide
which fits some cells pool), the stored contrast tables of the source run (self-check of the pooling
only), and, for the comparison, picks_by_unit.csv and picks_by_cell.csv of this folder.

How a cell's fits are found: every res_*.csv of a part folder is read and filtered on its COLUMNS
(model, q, seed, label, planted, ntrain, draw) the way the aggregation script of the cell's source
table filters them; no file name is built. A fit is one part file and one arm.

Standard library only. Writes one file, review_agreement.csv, next to this script; with --own-only
it writes nothing and reads neither picks_by_unit.csv nor picks_by_cell.csv.
Usage: python review_recount.py [--own-only]
"""
import collections
import csv
import glob
import json
import math
import os
import sys
from decimal import Decimal
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.dirname(HERE)
SRC = os.path.join(RESULTS, '2026-11_method_hybrid_kernels_pqk')
CENSUS = os.path.join(RESULTS, '2026-11_lead_census_all_runs', 'lca_lead_status.csv')
FLAG = 'pick or weight not stored'
RULES = ['avg', 'cka_select', 'cv_select', 'alignf']
SETS = {'H7': ['fid_b1', 'fid_rule', 'pqk_med', 'pqk_rule', 'rbf_g0.25', 'rbf_g1', 'rbf_g4'],
        'HB': ['fid_cv', 'fid_exp', 'pqk_cv', 'pqk_rule', 'rbf_g0.25', 'rbf_g1', 'rbf_g4']}
ALL_MEMBERS = ['fid_b1', 'fid_rule', 'fid_cv', 'fid_exp', 'pqk_med', 'pqk_rule', 'pqk_cv', 'rbf_g0.25', 'rbf_g1', 'rbf_g4']
QPREF, CPREF = ('fid_', 'pqk_'), ('rbf_',)
PUBLIC_MODEL = {'fashion-mnist': 'fmnist_coat_pullover'}
KIND = {'cka_select': 'selects one kernel', 'alignf': 'weights the kernels'}


def die(msg):
    print('STOP: ' + msg)
    sys.exit(2)


def need(cond, msg):
    if not cond:
        die(msg)


def mean(v):
    v = list(v)
    return math.fsum(v) / len(v)


# ----------------------------------------------------------------------------- part files
_parts = {}


def load(folder):
    """every res_*.csv of one part folder: its constant columns and its rows by method"""
    if folder in _parts:
        return _parts[folder]
    out = []
    files = sorted(glob.glob(os.path.join(SRC, folder, 'res_*.csv')))
    need(files, 'no part file in ' + folder)
    for f in files:
        with open(f, newline='') as fh:
            rows = list(csv.DictReader(fh))
        need(rows, 'empty part file ' + f)
        head = {k: rows[0][k] for k in ('model', 'q', 'seed', 'label', 'planted', 'ntrain', 'draw')}
        methods = {}
        for r in rows:
            need(all(r[k] == head[k] for k in head), 'columns not constant within ' + f)
            need(r['method'] not in methods, 'method twice in ' + f)
            methods[r['method']] = r
        out.append(dict(folder=folder, file=os.path.basename(f), model=head['model'], q=int(float(head['q'])), seed=int(float(head['seed'])), label=head['label'],
                        planted=head['planted'], ntrain=int(float(head['ntrain'])), draw=int(float(head['draw'])), n_test=rows[0].get('n_test', ''), m=methods))
    _parts[folder] = out
    return out


def num(p, method, metric):
    r = p['m'].get(method)
    if r is None:
        return None
    v = r.get(metric, '')
    if v is None or v.strip() == '' or v.strip().lower() == 'nan':
        return None
    return float(v)


# ----------------------------------------------------------------------------- which fits a cell pools (one function per aggregation script)
def pool_b_style(parts, arm, comp, metric):
    """aggregate_b.py per_seed_diff: per q a seed-by-method table, a minus b where both exist, per seed the mean over the q cells present"""
    byq = collections.defaultdict(dict)
    for p in parts:
        need(p['seed'] not in byq[p['q']], 'two part files for one q and seed in one cell: ' + p['file'])
        byq[p['q']][p['seed']] = p
    per, fits = collections.defaultdict(list), []
    for q in sorted(byq):
        for s in sorted(byq[q]):
            p = byq[q][s]
            a, b = num(p, arm, metric), num(p, comp, metric)
            if a is None or b is None:
                continue
            per[s].append(a - b)
            fits.append(p)
    return fits, {s: mean(v) for s, v in per.items()}


def pool_b02(parts, arm, comp, qs):
    """aggregate_b02.py contrasts: a seed counts only if every q of the regime is present; per seed the mean over q of each method, then a minus b"""
    bys = collections.defaultdict(dict)
    for p in parts:
        need(p['q'] not in bys[p['seed']], 'two part files for one q and seed in one cell: ' + p['file'])
        bys[p['seed']][p['q']] = p
    fits, d = [], {}
    for s in sorted(bys):
        if len(bys[s]) != len(qs):
            continue
        ps = [bys[s][q] for q in sorted(bys[s])]
        av = [num(p, arm, 'auc') for p in ps]
        bv = [num(p, comp, 'auc') for p in ps]
        av_, bv_ = [x for x in av if x is not None], [x for x in bv if x is not None]
        if not av_ or not bv_:
            continue
        d[s] = mean(av_) - mean(bv_)
        fits += [p for p, x in zip(ps, av) if x is not None]
    return fits, d


def pool_wide(new_folder, old_need, new_need, row_filter, arm, comp, comp_from_new):
    """aggregate_c12.py and aggregate_h2.py: stored rows of parts_b (unplanted, draw 0) joined to the control folder on (model, label, ntrain, draw, q, seed);
    a joined row is kept only if every method of the wide table has an AUC; per seed the mean over the rows of the cell"""
    key = lambda p: (p['model'], p['label'], p['ntrain'], p['draw'], p['q'], p['seed'])
    newk = {}
    for p in load(new_folder):
        need(key(p) not in newk, 'two control files with one key in ' + new_folder + ': ' + p['file'])
        newk[key(p)] = p
    seen, per, fits = set(), collections.defaultdict(list), []
    for p in load('parts_b'):
        if p['planted'] != 'none' or p['draw'] != 0:
            continue
        need(key(p) not in seen, 'two stored files with one key in parts_b: ' + p['file'])
        seen.add(key(p))
        n = newk.get(key(p))
        if n is None or not row_filter(p):
            continue
        if any(num(p, m, 'auc') is None for m in old_need) or any(num(n, m, 'auc') is None for m in new_need):
            continue
        per[p['seed']].append(num(p, arm, 'auc') - num(n if comp_from_new else p, comp, 'auc'))
        fits.append(p)
    return fits, {s: mean(v) for s, v in per.items()}


def parse_cell(c):
    if c.startswith('regime='):
        return 'regime', c[len('regime='):]
    if c.startswith('ntrain='):
        return 'ntrain', int(c[len('ntrain='):])
    if c.startswith('label='):
        return 'label', c[len('label='):]
    if c.startswith('q'):
        return 'q', c
    die('cell not understood: ' + c)


def source_row(src, want, numeric=()):
    """the one row of a stored contrast table of the source run that matches want (self-check of the pooling)"""
    with open(os.path.join(SRC, src), newline='') as fh:
        rows = list(csv.DictReader(fh))
    hit = []
    for r in rows:
        ok = True
        for k, v in want.items():
            if k in numeric:
                ok = ok and r[k].strip() != '' and float(r[k]) == float(v)
            else:
                ok = ok and r[k] == str(v)
        if ok:
            hit.append(r)
    need(len(hit) == 1, '%d rows of %s match %s' % (len(hit), src, want))
    r = hit[0]
    return float(r['mean_delta'] if 'mean_delta' in r else r['mean']), int(float(r['n_seeds'])), int(float(r['wins']))


def resolve(row):
    """census row -> (fits of the arm, per-seed differences, the matching row of the source table)"""
    src = os.path.basename(row['source_file'])
    arm, comp, enc, lab, metric = row['quantum_arm'], row['comparator'], row['encoder'], row['data_or_label'], row['metric']
    kind, val = parse_cell(row['cell'])
    need(arm.split('_', 1)[1] == comp.split('_', 1)[1], 'arm and comparator do not use the same rule: ' + row['cell_key'])
    QREG = {'q 4-256 pooled': lambda q: True, 'q 4-12': lambda q: q <= 12, 'q 64-256': lambda q: q >= 64}
    if src == 'b_contrasts.csv':            # aggregate_b.py lines 91, 107 to 109
        need(kind == 'regime' and val in QREG and lab == 'insurance', 'unexpected cell for ' + src)
        parts = [p for p in load('parts_b') if p['label'] == 'insurance' and p['planted'] == 'none' and p['ntrain'] >= 1800 and p['model'] == enc and QREG[val](p['q'])]
        fits, d = pool_b_style(parts, arm, comp, metric)
        ref = source_row(src, dict(regime=val, a=arm, b=comp, metric=metric, model=enc))
    elif src == 'c2_contrasts.csv':         # aggregate_b.py lines 140 to 155
        need(kind == 'ntrain' and lab == 'insurance', 'unexpected cell for ' + src)
        parts = [p for p in load('parts_b') if p['label'] == 'insurance' and p['planted'] == 'none' and p['ntrain'] < 1800 and p['draw'] == 0 and p['ntrain'] == val and p['model'] == enc]
        fits, d = pool_b_style(parts, arm, comp, metric)
        ref = source_row(src, dict(ntrain=val, a=arm, b=comp, metric=metric, model=enc), numeric=('ntrain',))
    elif src == 'c3_contrasts.csv':         # aggregate_b.py lines 160 to 171 (no filter on draw or size: checked through the one-file-per-q-and-seed rule)
        need(kind == 'label' and val == lab and lab != 'insurance', 'unexpected cell for ' + src)
        parts = [p for p in load('parts_b') if p['label'] == lab and p['planted'] == 'none' and p['model'] == enc]
        fits, d = pool_b_style(parts, arm, comp, metric)
        ref = source_row(src, dict(label=lab, a=arm, b=comp, metric=metric, model=enc))
    elif src == 'b02_contrasts.csv':        # aggregate_b02.py lines 22, 56 to 73
        need(kind == 'q' and val == 'q64-256' and metric == 'auc', 'unexpected cell for ' + src)
        qs = (64, 128, 256)
        parts = [p for p in load('parts_b02') if p['planted'] == 'none' and p['label'] == lab and p['model'] == enc and p['q'] in qs]
        fits, d = pool_b02(parts, arm, comp, qs)
        ref = source_row(src, dict(regime=val, label=lab, model=enc, a=arm, b=comp))
    elif src in ('b01_cells.csv', 'b01b_cells.csv'):
        need(kind == 'q' and val[1:].isdigit() and metric == 'auc' and lab in PUBLIC_MODEL, 'unexpected cell for ' + src)
        q, model = int(val[1:]), PUBLIC_MODEL[lab]
        st = {}
        for p in load('parts_b01'):
            if p['model'] == model and p['q'] == q and p['planted'] == 'none':
                need(p['seed'] not in st, 'two part files for one seed in the public cell: ' + p['file'])
                st[p['seed']] = p
        if src == 'b01_cells.csv':          # aggregate_b01.py lines 78 to 85
            fits, d = [], {}
            for s in sorted(st):
                a, b = num(st[s], arm, 'auc'), num(st[s], comp, 'auc')
                if a is not None and b is not None:
                    d[s] = a - b
                    fits.append(st[s])
            ref = source_row(src, dict(model=model, q=q, planted='none', a=arm, b=comp), numeric=('q',))
        else:                               # aggregate_b01b.py lines 59 to 66, 83 to 87: the seeds present in the control folder
            need(q == 64 and model == 'fmnist_coat_pullover' and comp.startswith(('C12_', 'C7m_')), 'unexpected cell for ' + src)
            new = {}
            for p in load('parts_b01b_c12' if comp.startswith('C12_') else 'parts_b01b_c7m'):
                need(p['seed'] not in new, 'two control files for one seed: ' + p['file'])
                new[p['seed']] = p
            fits, d = [], {}
            for s in sorted(set(st) & set(new)):
                a, b = num(st[s], arm, 'auc'), num(new[s], comp, 'auc')
                need(a is not None and b is not None, 'missing AUC in the public cell, seed %d' % s)
                d[s] = a - b
                fits.append(st[s])
            ref = source_row(src, dict(a=arm, b=comp))
    elif src in ('c12_contrasts.csv', 'h2_contrasts.csv'):
        need(metric == 'auc', 'unexpected metric for ' + src)
        if kind == 'ntrain':
            group, subset, filt = 'C2', str(val), (lambda p: p['label'] == 'insurance' and p['ntrain'] < 1800 and p['ntrain'] == val and p['model'] == enc)
        elif kind == 'label':
            need(val == lab and lab != 'insurance', 'unexpected cell for ' + src)
            group, subset, filt = 'C3', val, (lambda p: p['label'] == lab and p['model'] == enc)
        elif kind == 'regime' and val in ('q 4-12', 'q 64-256'):
            group, subset, filt = 'B', val, (lambda p: p['label'] == 'insurance' and p['ntrain'] >= 1800 and p['model'] == enc and QREG[val](p['q']))
        else:
            die('unexpected cell for ' + src)
        if src == 'c12_contrasts.csv':      # aggregate_c12.py lines 54, 67 to 71, 77 to 81, 93 to 103
            old_need = ['HB_' + r for r in RULES]
            new_need = [s + '_' + r for s in ('C7t', 'C12') for r in RULES]
            need(arm.startswith('HB_') and comp.startswith(('C12_', 'C7t_')), 'unexpected pair for ' + src)
            fits, d = pool_wide('parts_c12', old_need, new_need, filt, arm, comp, True)
        else:                               # aggregate_h2.py lines 73, 88 to 94, 113 to 128
            old_need = [s + '_' + r for s in ('HB', 'H7', 'C7', 'C7t') for r in RULES] + ['rbf_cv']
            new_need = [s + '_' + r for s in ('C7m', 'C7t') for r in RULES]
            need(arm.startswith(('HB_', 'H7_')) and comp.startswith(('C7m_', 'C7t_', 'C7_')), 'unexpected pair for ' + src)
            fits, d = pool_wide('parts_c7m', old_need, new_need, filt, arm, comp, comp.startswith('C7m_'))
        ref = source_row(src, dict(group=group, subset=subset, a=arm, b=comp, metric=metric, model=enc))
    else:
        die('source table not handled: ' + src)
    need(fits, 'no fit found for ' + row['cell_key'])
    return fits, d, ref


# ----------------------------------------------------------------------------- one fit: the stored pick or weights (RUNBOOK section 4)
def read_fit(p, arm):
    set_name, rule = arm.split('_', 1)
    need(set_name in SETS and rule in KIND, 'arm not handled: ' + arm)
    members = SETS[set_name]
    qm = [m for m in members if m.startswith(QPREF)]
    cm = [m for m in members if m.startswith(CPREF)]
    need(len(qm) + len(cm) == len(members), 'member neither quantum nor classical in ' + set_name)
    r = p['m'].get(arm)
    need(r is not None, 'no row of %s in %s' % (arm, p['file']))
    need(r['detail'].strip() != '', 'empty detail for %s in %s' % (arm, p['file']))
    raw = json.loads(r['detail'], parse_float=Decimal, parse_int=Decimal)
    need(isinstance(raw, dict) and raw, 'detail is not a set of weights for %s in %s' % (arm, p['file']))
    w = {}
    for k, v in raw.items():
        need(k in members, 'member %s not in the set of %s (%s)' % (k, arm, p['file']))
        w[k] = Fraction(v)
        need(w[k] > 0, 'weight not above zero in ' + p['file'])
    s = sum(w.values())
    a = sum(w[m] for m in qm if m in w)             # (a) stored weight of the quantum members
    b = 1 - s                                       # (b) weight that is not stored
    nq = sum(1 for m in qm if m in w)
    upper = a + min(b, Fraction(2, 100) * (len(qm) - nq))       # (c) as worded in section 4
    u = dict(unit='%s/%s|%s' % (p['folder'], p['file'], arm), folder=p['folder'], file=p['file'], arm=arm, rule=rule, set=set_name, w=w, n_stored=len(w), stored_sum=s, q_stored=a, c_stored=s - a,
             not_stored=b, n_q_stored=nq, upper=upper, upper_floor0=a + min(max(b, Fraction(0)), Fraction(2, 100) * (len(qm) - nq)), renorm=a / s, f1=r['f1'], auc=r['auc'], detail=r['detail'],
             model=p['model'], label=p['label'], q=p['q'], seed=p['seed'], ntrain=p['ntrain'], draw=p['draw'], n_test=p['n_test'], has_q=nq > 0, pick='', pick_class='', wclass='')
    if rule == 'cka_select':
        need(len(w) == 1 and s == 1, 'a selecting arm must store one member with weight 1: ' + p['file'])
        u['pick'] = next(iter(w))
        u['pick_class'] = 'quantum' if u['pick'] in qm else 'classical'
    elif nq > 0:
        u['wclass'] = 'above 0.02'
    elif b + Fraction(5, 10000) * len(w) < Fraction(1, 100):
        u['wclass'] = 'zero or below 0.01'
    else:
        u['wclass'] = 'not resolved below 0.08'
    return u


def f3(x):
    return '%.3f' % float(x)


def f6(x):
    return '%.6f' % float(x)


# ----------------------------------------------------------------------------- one cell: the reading rule (RUNBOOK section 7)
def read_cell(row, units, d, ref):
    arm = row['quantum_arm']
    rule = arm.split('_', 1)[1]
    n = len(units)
    c = dict(cell_key=row['cell_key'], source=os.path.basename(row['source_file']), arm=arm, comparator=row['comparator'], encoder=row['encoder'], label=row['data_or_label'], cell=row['cell'],
             metric=row['metric'], kind=KIND[rule], n_fits=n, seeds=len(d), qs=sorted({u['q'] for u in units}), folders=sorted({u['folder'] for u in units}),
             with_q=sum(u['has_q'] for u in units), classical_only=sum(not u['has_q'] for u in units),
             lead=mean(d[s] for s in sorted(d)), wins=sum(1 for v in d.values() if v > 0), ref=ref, units=units, row=row, seed_set=sorted(d),
             fit_sets=sorted({fit_set(u) for u in units}))
    need(row['selection_rule_kind'] == c['kind'], 'census kind differs from the arm: ' + row['cell_key'])
    need({u['seed'] for u in units} == set(d), 'seeds of the fits differ from the seeds of the contrast: ' + row['cell_key'])
    if rule == 'cka_select':
        picks = collections.Counter(u['pick'] for u in units)
        c['picks'] = picks
        c['n_quantum'] = sum(v for k, v in picks.items() if k.startswith(QPREF))
        c['n_classical'] = n - c['n_quantum']
        need(c['n_quantum'] == c['with_q'], 'internal count mismatch')
        c['status'] = 'quantum member in every fit' if c['n_classical'] == 0 else ('classical in every fit' if c['n_quantum'] == 0 else 'classical member in %d of %d fits' % (c['n_classical'], n))
    else:
        r = [u['renorm'] for u in units]
        c['w_mean'], c['w_min'], c['w_max'] = sum(r) / n, min(r), max(r)
        c['w_stored_mean'] = sum(u['q_stored'] for u in units) / n
        c['w_upper_mean'] = sum(u['upper'] for u in units) / n
        c['w_upper_floor0_mean'] = sum(u['upper_floor0'] for u in units) / n
        c['no_q'] = sum(not u['has_q'] for u in units)
        c['no_q_zero'] = sum(u['wclass'] == 'zero or below 0.01' for u in units)
        c['no_q_unres'] = sum(u['wclass'] == 'not resolved below 0.08' for u in units)
        c['member_mean_renorm'] = {m: sum(u['w'].get(m, Fraction(0)) / u['stored_sum'] for u in units) / n for m in SETS[arm.split('_', 1)[0]]}
        c['member_mean_stored'] = {m: sum(u['w'].get(m, Fraction(0)) for u in units) / n for m in SETS[arm.split('_', 1)[0]]}
        c['status'] = 'weight on the quantum members: mean %s, zero in %d of %d fits' % (f3(c['w_mean']), c['no_q'], n)
    return c


def multiset(items):
    cnt = collections.Counter(items)
    return '; '.join('%s x%d' % (k, v) for k, v in sorted(cnt.items(), key=lambda kv: (-int(kv[0].split(' of ')[1]), -int(kv[0].split(' of ')[0]))))


def fit_set(u):
    """the label picks_by_unit.csv gives a set of fits: part folder, encoder or data, label, size tag and draw of the file name, arm (no q)"""
    tail = u['file'][:-len('.csv')].split('_')
    need(len(tail) >= 3 and tail[-3].startswith('n') and tail[-2].startswith('d') and tail[-1].startswith('s'), 'file name not understood: ' + u['file'])
    return '%s|%s|%s|%s|%s|%s' % (u['folder'], u['model'], u['label'], tail[-3], tail[-2], u['arm'])


def seed_range(ss):
    ss = sorted(ss)
    return '%d-%d' % (ss[0], ss[-1]) if ss == list(range(ss[0], ss[-1] + 1)) else ';'.join(map(str, ss))


def frac(text):
    try:
        return Fraction(text.strip())
    except (ValueError, ZeroDivisionError):
        return None


def same_rounded(mine, text):
    """their value is a rounded decimal: agree if the reviewer's exact value rounds to it"""
    t = frac(text)
    if t is None:
        return False
    dec = len(text.strip().split('.')[1]) if '.' in text else 0
    return abs(Fraction(mine) - t) <= Fraction(1, 2 * 10 ** dec)


def same_float(a, text, tol=0.0):
    try:
        return abs(float(a) - float(text)) <= tol
    except ValueError:
        return False


def wtxt(w):
    return '; '.join('%s: %s' % (m, f3(w[m])) for m in ALL_MEMBERS if m in w)


def main():
    own_only = '--own-only' in sys.argv[1:]
    with open(CENSUS, newline='') as fh:
        census = [r for r in csv.DictReader(fh) if r['selection_flag'] == FLAG]
    cells, allu = [], {}
    for row in census:
        fits, d, ref = resolve(row)
        units = []
        for p in fits:
            u = read_fit(p, row['quantum_arm'])
            u = allu.setdefault(u['unit'], u)
            units.append(u)
        need(len({u['unit'] for u in units}) == len(units), 'a fit twice in one cell')
        cells.append(read_cell(row, units, d, ref))
    need(len({c['cell_key'] for c in cells}) == len(cells), 'cell_key not unique among the target cells')

    # ---- own per-cell table
    print('OWN TABLE (%d cells)' % len(cells))
    for i, c in enumerate(cells):
        head = '%2d %-18s %-13s vs %-15s %-16s %-16s %-22s %-3s fits %3d seeds %3d q %s' % (i, c['source'], c['arm'], c['comparator'], c['encoder'], c['label'], c['cell'], c['metric'], c['n_fits'], c['seeds'],
                                                                                 ','.join(map(str, c['qs'])))
        if 'picks' in c:
            body = 'quantum %d classical %d | %s' % (c['n_quantum'], c['n_classical'], '; '.join('%s %d' % kv for kv in sorted(c['picks'].items(), key=lambda kv: (-kv[1], kv[0]))))
        else:
            body = 'mean %s min %s max %s | stored %s upper %s | no stored quantum member %d (zero %d, not resolved %d)' % (f3(c['w_mean']), f3(c['w_min']), f3(c['w_max']), f3(c['w_stored_mean']), f3(c['w_upper_mean']),
                                                                                                                 c['no_q'], c['no_q_zero'], c['no_q_unres'])
        print(head + '\n      ' + body + '\n      status: ' + c['status'])

    # ---- self-check of the pooling: the stored lead of the source table recomputed from the fits found
    selfcheck = []
    for c in cells:
        rm, rn, rw = c['ref']
        ok = abs(c['lead'] - rm) <= 1e-9 and c['seeds'] == rn and c['wins'] == rw
        selfcheck.append(ok)
    print('\nSELF-CHECK of the pooling (lead, seeds and seeds won of the source table reproduced from the fits found): %d of %d cells' % (sum(selfcheck), len(cells)))

    # ---- totals from the reviewer's own per-cell and per-fit results
    sel = [c for c in cells if 'picks' in c]
    wei = [c for c in cells if 'picks' not in c]
    us = [u for u in allu.values() if u['rule'] == 'cka_select']
    uw = [u for u in allu.values() if u['rule'] == 'alignf']
    some = [c for c in sel if 0 < c['n_classical'] < c['n_fits']]

    def tag(c):
        if c['label'] == 'insurance':
            return 'insurance ' + c['cell']
        return c['label']
    T = collections.OrderedDict()
    T['target cells'] = str(len(cells))
    T['cells of an arm that selects one kernel'] = str(len(sel))
    T['cells of an arm that weights the kernels'] = str(len(wei))
    T['distinct fits of an arm'] = str(len(allu))
    T['selecting arms: distinct fits'] = str(len(us))
    T['selecting arms: distinct fits with a quantum member picked'] = str(sum(u['pick_class'] == 'quantum' for u in us))
    T['selecting arms: distinct fits with a classical RBF picked'] = str(sum(u['pick_class'] == 'classical' and u['pick'].startswith('rbf_') for u in us))
    T['selecting arms: cells with a quantum member in every fit'] = str(sum(c['n_classical'] == 0 for c in sel))
    T['selecting arms: cells with a classical member in some fits'] = str(len(some))
    T['selecting arms: cells with classical in every fit'] = str(sum(c['n_quantum'] == 0 for c in sel))
    T['selecting arms: classical picks in the cells that have some'] = '; '.join(sorted('%s: %d of %d' % (tag(c), c['n_classical'], c['n_fits']) for c in some))
    T['weighting arms: distinct fits'] = str(len(uw))
    T['weighting arms: mean weight on the quantum members over the distinct fits'] = f3(sum(u['renorm'] for u in uw) / len(uw)) if uw else ''
    T['weighting arms: smallest cell mean of the weight on the quantum members'] = f3(min(c['w_mean'] for c in wei))
    T['weighting arms: largest cell mean of the weight on the quantum members'] = f3(max(c['w_mean'] for c in wei))
    T['weighting arms: cells with a mean weight above one half'] = str(sum(c['w_mean'] > Fraction(1, 2) for c in wei))
    T['weighting arms: cells where every fit has a stored quantum member'] = str(sum(c['no_q'] == 0 for c in wei))
    T['weighting arms: cells with fits without a stored quantum member'] = str(sum(c['no_q'] > 0 for c in wei))
    T['weighting arms: fits without a stored quantum member in those cells'] = multiset('%d of %d' % (c['no_q'], c['n_fits']) for c in wei if c['no_q'] > 0)
    T['weighting arms: distinct fits with no stored quantum member'] = str(sum(not u['has_q'] for u in uw))
    REPORTED = collections.OrderedDict([
        ('target cells', '33'), ('cells of an arm that selects one kernel', '10'), ('cells of an arm that weights the kernels', '23'), ('distinct fits of an arm', '1280'),
        ('selecting arms: distinct fits', '540'), ('selecting arms: distinct fits with a quantum member picked', '421'), ('selecting arms: distinct fits with a classical RBF picked', '119'),
        ('selecting arms: cells with a quantum member in every fit', '4'), ('selecting arms: cells with a classical member in some fits', '6'), ('selecting arms: cells with classical in every fit', '0'),
        ('selecting arms: classical picks in the cells that have some', '; '.join(sorted(['fashion-mnist: 79 of 100', 'fashion-mnist: 79 of 100', 'insurance ntrain=283: 15 of 40', 'insurance ntrain=400: 14 of 40',
                                                                                         'Lung Opacity: 6 of 60', 'Support Devices: 5 of 60']))),
        ('weighting arms: distinct fits', '740'), ('weighting arms: mean weight on the quantum members over the distinct fits', '0.618'),
        ('weighting arms: smallest cell mean of the weight on the quantum members', '0.220'), ('weighting arms: largest cell mean of the weight on the quantum members', '1.000'),
        ('weighting arms: cells with a mean weight above one half', '21'), ('weighting arms: cells where every fit has a stored quantum member', '12'),
        ('weighting arms: cells with fits without a stored quantum member', '11'),
        ('weighting arms: fits without a stored quantum member in those cells', multiset(['59 of 100'] * 2 + ['8 of 120'] * 2 + ['7 of 40'] + ['2 of 60'] + ['1 of 60'] * 5)),
        ('weighting arms: distinct fits with no stored quantum member', '78')])
    # totals stated in RUNBOOK.md (section 3 and amendment 1), checked beside the totals of the first report
    arms = collections.Counter(c['arm'] for c in cells)
    X = collections.OrderedDict()
    X['runbook section 3: cells per arm'] = '; '.join('%s %d' % (a, arms[a]) for a in sorted(arms))
    X['runbook section 3: distinct sets of fits (a set = the fits one cell pools)'] = str(len({frozenset(u['unit'] for u in c['units']) for c in cells}))
    X['runbook section 3: distinct sets of fits when q is left out of the set (the fit_set label)'] = str(len({fs for c in cells for fs in c['fit_sets']}))
    X['runbook section 3: fits summed over the cells'] = str(sum(c['n_fits'] for c in cells))
    X['runbook amendment 1: distinct fits in parts_b'] = str(sum(u['folder'] == 'parts_b' for u in allu.values()))
    X['runbook amendment 1: distinct fits in parts_b02 and parts_b01'] = str(sum(u['folder'] in ('parts_b02', 'parts_b01') for u in allu.values()))
    X['runbook amendment 1: weighting fits whose whole stored weight (1.000) is on one member'] = str(sum(u['n_stored'] == 1 and u['stored_sum'] == 1 for u in uw))
    XREP = collections.OrderedDict([('runbook section 3: cells per arm', 'H7_alignf 10; H7_cka_select 2; HB_alignf 13; HB_cka_select 8'),
                                    ('runbook section 3: distinct sets of fits (a set = the fits one cell pools)', '19'),
                                    ('runbook section 3: distinct sets of fits when q is left out of the set (the fit_set label)', '19'),
                                    ('runbook section 3: fits summed over the cells', '2320'), ('runbook amendment 1: distinct fits in parts_b', '840'),
                                    ('runbook amendment 1: distinct fits in parts_b02 and parts_b01', '440'),
                                    ('runbook amendment 1: weighting fits whose whole stored weight (1.000) is on one member', '105')])
    print('\nTOTALS (reviewer | reported | agrees)')
    for k in T:
        print('  %-78s %s | %s | %s' % (k, T[k], REPORTED[k], 'yes' if T[k] == REPORTED[k] else 'NO'))
    for k in X:
        print('  %-78s %s | %s | %s' % (k, X[k], XREP[k], 'yes' if X[k] == XREP[k] else 'NO'))
    neg = [u for u in allu.values() if u['not_stored'] < 0]
    print('\nNOTE fits whose stored weights sum to more than 1 (weight not stored below zero): %d; fits where the upper bound of section 4 (c) as worded falls below the stored weight: %d' % (
        len(neg), sum(u['upper'] < u['q_stored'] for u in allu.values())))
    if own_only:
        print('\n--own-only: picks_by_unit.csv and picks_by_cell.csv not opened, nothing written')
        return

    # ================================================================= comparison (everything above is computed before the two tables are opened)
    OUT = []
    VARIANT = ' [second reading: weight not stored floored at zero]'

    def add(scope, key, field, mine, theirs, ok):
        OUT.append([scope, key, field, str(mine), str(theirs), 'yes' if ok else 'no'])
        return bool(ok)

    # ---- cells against picks_by_cell.csv
    with open(os.path.join(HERE, 'picks_by_cell.csv'), newline='') as fh:
        tc = list(csv.DictReader(fh))
    tcell = {}
    for r in tc:
        need(r['cell_key'] not in tcell, 'cell_key twice in picks_by_cell.csv')
        tcell[r['cell_key']] = r
    add('cell', 'all cells', 'number of target cells against rows of picks_by_cell.csv', len(cells), len(tc), len(cells) == len(tc))
    extra = sorted(set(tcell) - {c['cell_key'] for c in cells})
    add('cell', 'all cells', 'rows of picks_by_cell.csv that are not target cells of the census', 0, len(extra), not extra)
    cell_bad = collections.OrderedDict()
    for i, c in enumerate(cells):
        t, k, row = tcell.get(c['cell_key']), c['cell_key'], c['row']
        if t is None:
            add('cell', k, 'row in picks_by_cell.csv', 'target cell', 'missing', False)
            cell_bad[i] = ['row missing']
            continue
        res = []

        def cc(field, mine, ok, theirs=None, counts=True):
            ok = add('cell', k, field, mine, t[field.split(' [')[0]] if theirs is None else theirs, ok)
            if counts and not ok:
                res.append(field)
        for f in ('source_file', 'quantum_arm', 'comparator', 'encoder', 'data_or_label', 'cell', 'metric', 'selection_rule_kind', 'label_class'):
            cc(f, row[f], row[f] == t[f])
        cc('fit_set', ';'.join(c['fit_sets']), ';'.join(c['fit_sets']) == t['fit_set'])
        cc('q_cells', ';'.join(map(str, c['qs'])), ';'.join(map(str, c['qs'])) == t['q_cells'])
        cc('seeds', seed_range(c['seed_set']), seed_range(c['seed_set']) == t['seeds'])
        cc('fits', c['n_fits'], str(c['n_fits']) == t['fits'])
        cc('fits_with_a_quantum_member', c['with_q'], str(c['with_q']) == t['fits_with_a_quantum_member'])
        cc('fits_classical_only', c['classical_only'], str(c['classical_only']) == t['fits_classical_only'])
        cc('status', c['status'], c['status'] == t['status'])
        cc('lead_recomputed', repr(c['lead']), same_float(c['lead'], t['lead_recomputed'], 1e-12))
        cc('lead_stored', repr(c['ref'][0]), same_float(c['ref'][0], t['lead_stored']))
        wf = ('quantum_weight_mean', 'quantum_weight_min', 'quantum_weight_max', 'quantum_weight_mean_stored', 'quantum_weight_mean_upper', 'fits_without_a_stored_quantum_member',
              'of_these_zero_or_below_0.01', 'of_these_not_resolved_below_0.08', 'member_weights_mean')
        if 'picks' in c:
            mine = '; '.join('%s: %d' % kv for kv in sorted(c['picks'].items(), key=lambda kv: (-kv[1], kv[0])))
            theirs = {}
            for part in [x for x in t['picks'].split(';') if x.strip()]:
                m, v = part.rsplit(':', 1)
                theirs[m.strip()] = int(v)
            cc('picks', mine, theirs == dict(c['picks']))
            for f in wf:
                cc(f, '', t[f].strip() == '')
        else:
            cc('picks', '', t['picks'].strip() == '')
            for f, v in (('quantum_weight_mean', c['w_mean']), ('quantum_weight_min', c['w_min']), ('quantum_weight_max', c['w_max']), ('quantum_weight_mean_stored', c['w_stored_mean']),
                         ('quantum_weight_mean_upper', c['w_upper_mean'])):
                cc(f, f6(v), same_rounded(v, t[f]))
            cc('quantum_weight_mean_upper' + VARIANT, f6(c['w_upper_floor0_mean']), same_rounded(c['w_upper_floor0_mean'], t['quantum_weight_mean_upper']), counts=False)
            cc('fits_without_a_stored_quantum_member', c['no_q'], str(c['no_q']) == t['fits_without_a_stored_quantum_member'])
            cc('of_these_zero_or_below_0.01', c['no_q_zero'], str(c['no_q_zero']) == t['of_these_zero_or_below_0.01'])
            cc('of_these_not_resolved_below_0.08', c['no_q_unres'], str(c['no_q_unres']) == t['of_these_not_resolved_below_0.08'])
            theirs = {}
            for part in [x for x in t['member_weights_mean'].split(';') if x.strip()]:
                m, v = part.rsplit(':', 1)
                theirs[m.strip()] = v.strip()
            mr, ms = c['member_mean_renorm'], c['member_mean_stored']
            ok_r = set(theirs) == set(mr) and all(same_rounded(mr[m], theirs[m]) for m in mr)
            ok_s = set(theirs) == set(ms) and all(same_rounded(ms[m], theirs[m]) for m in ms)
            cc('member_weights_mean', '; '.join('%s: %s' % (m, f6(mr[m])) for m in mr), ok_r)
            cc('member_weights_mean [second reading: stored weights, not renormalised]', '; '.join('%s: %s' % (m, f6(ms[m])) for m in ms), ok_s, counts=False)
        # the reviewer's own checks of the cell (not a comparison with picks_by_cell.csv)
        add('cell', k, 'reviewer self-check: number of seeds against the census column seeds', c['seeds'], row['seeds'], str(c['seeds']) == row['seeds'].strip())
        add('cell', k, 'reviewer self-check: lead, seeds and seeds won of the source table reproduced from the reviewer fits', 'mean %r, seeds %d, won %d' % (c['lead'], c['seeds'], c['wins']),
            'mean %r, seeds %d, won %d' % c['ref'], abs(c['lead'] - c['ref'][0]) <= 1e-9 and c['seeds'] == c['ref'][1] and c['wins'] == c['ref'][2])
        if res:
            cell_bad[i] = res

    # ---- totals
    for k in T:
        add('totals', k, 'value', T[k], REPORTED[k], T[k] == REPORTED[k])
    for k in X:
        add('totals', k, 'value', X[k], XREP[k], X[k] == XREP[k])

    # ---- fits against picks_by_unit.csv
    with open(os.path.join(HERE, 'picks_by_unit.csv'), newline='') as fh:
        tu = list(csv.DictReader(fh))
    tmap = {}
    for r in tu:
        k = '%s/%s|%s' % (r['parts'], r['file'], r['arm'])
        need(k not in tmap, 'a fit twice in picks_by_unit.csv: ' + k)
        tmap[k] = r
    only_mine, only_theirs = sorted(set(allu) - set(tmap)), sorted(set(tmap) - set(allu))
    add('fits', 'all fits', 'number of distinct fits against rows of picks_by_unit.csv', len(allu), len(tu), len(allu) == len(tu))
    add('fits', 'all fits', 'fits of the reviewer that have no row in picks_by_unit.csv', len(only_mine), 0, not only_mine)
    add('fits', 'all fits', 'rows of picks_by_unit.csv that are not a fit of the reviewer', 0, len(only_theirs), not only_theirs)
    per_field, diffs, bad_units, bad_four = collections.OrderedDict(), [], set(), set()
    FOUR = ('pick', 'stored weights', 'f1', 'auc')

    def cu(u, field, mine, theirs, ok):
        st = per_field.setdefault(field, [0, 0])
        st[0] += 1
        st[1] += bool(ok)
        if not ok:
            diffs.append(['fits', u['unit'], field, str(mine), str(theirs), 'no'])
            if VARIANT not in field:
                bad_units.add(u['unit'])
            if field in FOUR:
                bad_four.add(u['unit'])
    for k in sorted(set(allu) & set(tmap)):
        u, t = allu[k], tmap[k]
        fs = fit_set(u)
        cu(u, 'unit_id', u['unit'], t['unit_id'], u['unit'] == t['unit_id'])
        cu(u, 'fit_set', fs, t['fit_set'], fs == t['fit_set'])
        cu(u, 'encoder_or_data', u['model'], t['encoder_or_data'], u['model'] == t['encoder_or_data'])
        cu(u, 'label', u['label'], t['label'], u['label'] == t['label'])
        cu(u, 'ntag', fs.split('|')[3][1:], t['ntag'], fs.split('|')[3][1:] == t['ntag'].strip())
        cu(u, 'draw', u['draw'], t['draw'], str(u['draw']) == t['draw'].strip())
        cu(u, 'q', u['q'], t['q'], str(u['q']) == t['q'].strip())
        cu(u, 'seed', u['seed'], t['seed'], str(u['seed']) == t['seed'].strip())
        cu(u, 'train_rows', u['ntrain'], t['train_rows'], str(u['ntrain']) == t['train_rows'].strip())
        cu(u, 'test_rows', u['n_test'], t['test_rows'], u['n_test'].strip() == t['test_rows'].strip())
        cu(u, 'member_set', u['set'], t['member_set'], u['set'] == t['member_set'])
        cu(u, 'rule', u['rule'], t['rule'], u['rule'] == t['rule'])
        cu(u, 'rule_kind', KIND[u['rule']], t['rule_kind'], KIND[u['rule']] == t['rule_kind'])
        cu(u, 'detail_stored', u['detail'], t['detail_stored'], u['detail'] == t['detail_stored'])
        try:
            tw = {m: Fraction(v) for m, v in json.loads(t['detail_stored'], parse_float=Decimal, parse_int=Decimal).items()}
        except (ValueError, AttributeError, TypeError):
            tw = None
        cu(u, 'stored weights', wtxt(u['w']), t['detail_stored'], tw == u['w'])
        cu(u, 'members_stored', u['n_stored'], t['members_stored'], str(u['n_stored']) == t['members_stored'].strip())
        cu(u, 'pick', u['pick'], t['pick'], u['pick'] == t['pick'].strip())
        cu(u, 'pick_class', u['pick_class'], t['pick_class'], u['pick_class'] == t['pick_class'].strip())
        for m in ALL_MEMBERS:
            tv = t['w_' + m].strip()
            if m not in SETS[u['set']]:
                cu(u, 'w_' + m, '', tv, tv == '')
            else:
                mine = u['w'].get(m, Fraction(0))
                cu(u, 'w_' + m, f3(mine), tv, frac(tv) == mine)
        for f, v in (('w_stored_sum', u['stored_sum']), ('w_not_stored', u['not_stored']), ('w_quantum_stored', u['q_stored']), ('w_classical_stored', u['c_stored']), ('w_quantum_upper', u['upper'])):
            cu(u, f, f3(v), t[f], frac(t[f]) == v)
        cu(u, 'w_not_stored' + VARIANT, f3(max(u['not_stored'], Fraction(0))), t['w_not_stored'], frac(t['w_not_stored']) == max(u['not_stored'], Fraction(0)))
        cu(u, 'w_quantum_upper' + VARIANT, f3(u['upper_floor0']), t['w_quantum_upper'], frac(t['w_quantum_upper']) == u['upper_floor0'])
        cu(u, 'w_quantum_renormalised', f6(u['renorm']), t['w_quantum_renormalised'], same_rounded(u['renorm'], t['w_quantum_renormalised']))
        cu(u, 'quantum_weight_class', u['wclass'], t['quantum_weight_class'], u['wclass'] == t['quantum_weight_class'].strip())
        cu(u, 'quantum_member_in_fit', 'yes' if u['has_q'] else 'no', t['quantum_member_in_fit'], ('yes' if u['has_q'] else 'no') == t['quantum_member_in_fit'].strip())
        cu(u, 'f1', u['f1'], t['f1'], u['f1'] == t['f1'] or same_float(u['f1'], t['f1']))
        cu(u, 'auc', u['auc'], t['auc'], u['auc'] == t['auc'] or same_float(u['auc'], t['auc']))
    for f, (n, a) in per_field.items():
        add('fits', 'all fits', f, '%d fits compared' % n, '%d agree' % a, n == a)
    for k in only_mine:
        add('fits', k, 'row in picks_by_unit.csv', 'fit of a target cell', 'missing', False)
    for k in only_theirs:
        add('fits', k, 'fit of a target cell', 'not pooled by any target cell', 'row present', False)
    OUT.extend(diffs)

    out_path = os.path.join(HERE, 'review_agreement.csv')
    with open(out_path, 'w', newline='') as fh:
        wr = csv.writer(fh, lineterminator='\n')
        wr.writerow(['scope', 'key', 'field', 'reviewer_value', 'their_value', 'agrees'])
        wr.writerows(OUT)

    # ---- summary
    common = len(set(allu) & set(tmap))
    print('\nCELLS against picks_by_cell.csv: %d of %d agree on every compared field' % (len(cells) - len(cell_bad), len(cells)))
    for i, fields in cell_bad.items():
        print('  cell %d differs in: %s' % (i, ', '.join(fields)))
    for r in OUT:
        if r[0] == 'cell' and r[5] == 'no' and '[second reading' not in r[2]:
            print('  NO  %s | %s | reviewer %s | theirs %s' % (r[1], r[2], r[3], r[4]))
    second = [r for r in OUT if r[0] == 'cell' and '[second reading' in r[2]]
    for name in sorted({r[2] for r in second}):
        rr = [r for r in second if r[2] == name]
        print('  %s: agrees in %d of %d weighting cells' % (name, sum(r[5] == 'yes' for r in rr), len(rr)))
    print('\nFITS against picks_by_unit.csv: %d distinct fits of the reviewer, %d rows of theirs, %d in common, %d only reviewer, %d only theirs' % (len(allu), len(tu), common, len(only_mine), len(only_theirs)))
    print('  fits that agree on pick, stored weights, f1 and auc: %d of %d' % (common - len(bad_four), common))
    print('  fits that agree on every compared field (first reading): %d of %d' % (common - len(bad_units), common))
    for f, (n, a) in per_field.items():
        if n != a:
            print('  field %-70s %d of %d agree' % (f, a, n))
    shown = 0
    for r in diffs:
        if VARIANT not in r[2] and shown < 15:
            print('  NO  %s | %s | reviewer %s | theirs %s' % (r[1], r[2], r[3], r[4]))
            shown += 1
    print('\nwrote %s: %d lines (%d with agrees = no)' % (out_path, len(OUT), sum(r[5] == 'no' for r in OUT)))


if __name__ == '__main__':
    main()
