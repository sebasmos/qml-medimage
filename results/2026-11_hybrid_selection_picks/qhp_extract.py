#!/usr/bin/env python3
"""qhp_extract.py: reads, from the stored part files of the source run, the pick or the weights of every fit behind the
target cells (targets.csv), and runs the four checks of RUNBOOK.md section 6.

Writes next to this script:
  picks_by_unit.csv            one row per fit of an arm: selected member or stored weights, bounds, stored F1 and AUC
  fidelity.csv                 per fit: check 1 (file against the tracked checksum list) and check 4 (score of the picked member;
                               an AUC difference is also given as a number of pairs of test rows, RUNBOOK.md amendment 1)
  fidelity_cells.csv           per target cell: check 2 (the stored lead recomputed from the part files)
  fidelity_stored_weights.csv  check 3 (the tracked table weights_per_seed.csv reproduced by this reader)

Standard library only. Nothing of the source run is imported or rerun. A missing file, an empty detail, an unknown member
or a selecting arm with more than one member stops the script.

Pin list (RUNBOOK.md, amendment 2, point 3): part_files.md5 holds the md5 and the name of every part file the tables of this
folder rest on. At the start every listed file is hashed again; a file that is read and is not in the list with the same
hash stops the run. --write-pins adds the files read to the list instead of checking them.
  python3 qhp_extract.py [--write-pins]
"""
import csv
import datetime
import hashlib
import io
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
SRCNAME = '2026-11_method_hybrid_kernels_pqk'
SRC = os.path.join(HERE, '..', SRCNAME)
PIN_FILE = os.path.join(HERE, 'part_files.md5')
PINS, READ = None, {}       # pinned hashes (None while the list is being written); files read in this run
SETS = {'H7': ['fid_b1', 'fid_rule', 'pqk_med', 'pqk_rule', 'rbf_g0.25', 'rbf_g1', 'rbf_g4'],        # run_b.py:304
        'HB': ['fid_cv', 'fid_exp', 'pqk_cv', 'pqk_rule', 'rbf_g0.25', 'rbf_g1', 'rbf_g4']}          # run_b.py:305
QUANTUM = ['fid_b1', 'fid_rule', 'fid_cv', 'fid_exp', 'pqk_med', 'pqk_rule', 'pqk_cv']
CLASSICAL = ['rbf_g0.25', 'rbf_g1', 'rbf_g4']
SEL, WGT = 'selects one kernel', 'weights the kernels'
RULE_KIND = {'cka_select': SEL, 'cv_select': SEL, 'alignf': WGT}
NAME_WITH_PLANTED = ('parts_b', 'parts_b02', 'parts_b01')      # their file names carry the planted tag (run_b.py, function compute)
TOL_EXACT, TOL = 1e-12, 1e-9

UNIT_COLS = (['unit_id', 'fit_set', 'parts', 'file', 'encoder_or_data', 'label', 'ntag', 'draw', 'q', 'seed', 'train_rows', 'test_rows', 'arm', 'member_set', 'rule', 'rule_kind',
              'detail_stored', 'members_stored', 'pick', 'pick_class'] + ['w_' + m for m in QUANTUM + CLASSICAL] +
             ['w_stored_sum', 'w_not_stored', 'w_quantum_stored', 'w_classical_stored', 'w_quantum_upper', 'w_quantum_renormalised', 'quantum_weight_class', 'quantum_member_in_fit', 'f1', 'auc'])
FID_COLS = ['unit_id', 'fit_set', 'arm', 'rule_kind', 'f1_stored', 'auc_stored', 'check_kind', 'reference_row', 'f1_reference', 'auc_reference', 'f1_difference', 'auc_difference',
            'test_rows', 'test_positives', 'auc_difference_in_pairs_of_test_rows', 'check_result', 'file_md5', 'md5_against_tracked_list', 'file_modified']
CELL_COLS = ['cell_key', 'quantum_arm', 'comparator', 'metric', 'stored_table', 'stored_table_row', 'lead_stored', 'lead_recomputed', 'lead_difference', 'seeds_stored', 'seeds_recomputed',
             'wins_stored', 'wins_recomputed', 'census_lead_main', 'census_difference', 'lead_check', 'arm_parts', 'arm_files', 'arm_files_md5_match', 'arm_files_md5_differ',
             'arm_files_without_tracked_list', 'comparator_parts', 'comparator_files', 'comparator_files_md5_match', 'comparator_files_md5_differ', 'comparator_files_without_tracked_list']
SW_COLS = ['encoder', 'q', 'arm', 'rows_tracked', 'rows_reproduced', 'largest_absolute_difference', 'picks_compared', 'picks_identical']


def rd(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def wr(name, cols, rows):
    with open(os.path.join(HERE, name), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------- pin list of the part files
def read_pins():
    pins = {}
    if os.path.isfile(PIN_FILE):
        with open(PIN_FILE) as f:
            for line in f:
                h, n = line.rstrip('\n').split('  ', 1)
                pins[n] = h
    return pins


def start_pins(write):
    """Before anything is read: every pinned file is hashed again (names are relative to results/)."""
    global PINS
    if write:
        PINS = None
        return
    PINS = read_pins()
    if not PINS:
        raise SystemExit('no pin list (part_files.md5): run once with --write-pins')
    bad = []
    for n, h in sorted(PINS.items()):
        path = os.path.join(RES, n)
        if not os.path.isfile(path) or hashlib.md5(open(path, 'rb').read()).hexdigest() != h:
            bad.append(n)
    if bad:
        raise SystemExit('%d pinned part files are missing or changed, the first: %s' % (len(bad), bad[0]))
    print('pin list: %d part files hashed again, all as pinned' % len(PINS), flush=True)


def pin_check(name, md5):
    READ[name] = md5
    if PINS is not None and PINS.get(name) != md5:
        raise SystemExit('part file is not in the pin list with this hash: ' + name)


def write_pins():
    pins = read_pins()
    pins.update(READ)
    with open(PIN_FILE, 'w') as f:
        for n in sorted(pins):
            f.write('%s  %s\n' % (pins[n], n))
    print('pin list written: %d part files (%d read in this run)' % (len(pins), len(READ)), flush=True)


# ---------------------------------------------------------------- part files
TRACKED = {}
with open(os.path.join(SRC, 'parts_r4_checksums.md5')) as _f:
    for _line in _f:
        _h, _n = _line.rstrip('\n').split(None, 1)
        TRACKED[_n.strip().lstrip('*').lstrip('./')] = _h
TRACKED_FOLDERS = {n.split('/')[0] for n in TRACKED}
_FILES = {}


def part_path(parts, model, label, q, ntag, draw, seed):
    mid = '_none' if parts in NAME_WITH_PLANTED else ''
    return os.path.join(SRC, parts, 'res_%s_q%s_%s%s_n%s_d%s_s%d.csv' % (model, q, label.replace(' ', '_'), mid, ntag, draw, seed))


def load(parts, model, label, q, ntag, draw, seed):
    path = part_path(parts, model, label, q, ntag, draw, seed)
    if path in _FILES:
        return _FILES[path]
    if not os.path.isfile(path):
        raise SystemExit('missing part file: ' + path)
    raw = open(path, 'rb').read()
    by = {}
    for r in csv.DictReader(io.StringIO(raw.decode('utf-8'), newline='')):
        if r['method'] in by:
            raise SystemExit('two rows of %s in %s' % (r['method'], path))
        if not (r['model'] == model and int(float(r['q'])) == int(q) and int(float(r['seed'])) == seed and r['label'] == label and r['planted'] == 'none' and int(float(r['draw'])) == int(draw)):
            raise SystemExit('columns of %s do not agree with its name' % path)
        if int(ntag) and int(float(r['ntrain'])) != int(ntag):
            raise SystemExit('training rows of %s do not agree with its name' % path)
        by[r['method']] = r
    md5 = hashlib.md5(raw).hexdigest()
    rel = parts + '/' + os.path.basename(path)
    pin_check(SRCNAME + '/' + rel, md5)
    if parts not in TRACKED_FOLDERS:
        st = 'no tracked list for this folder'
    elif rel not in TRACKED:
        st = 'not in the tracked list'
    else:
        st = 'match' if TRACKED[rel] == md5 else 'differs'
    _FILES[path] = dict(rows=by, md5=md5, md5_status=st, rel=rel, modified=datetime.datetime.fromtimestamp(os.path.getmtime(path)).strftime('%Y-%m-%d %H:%M:%S'))
    return _FILES[path]


def weights_of(arm, detail, where):
    sname, rule = arm.split('_', 1)
    if not detail:
        raise SystemExit('empty detail of %s in %s' % (arm, where))
    w = {k: float(v) for k, v in json.loads(detail).items()}
    for k in w:
        if k not in SETS[sname]:
            raise SystemExit('member %s of %s in %s is not in the set %s' % (k, arm, where, sname))
    return sname, rule, w


# ---------------------------------------------------------------- check 4: another row of the file that fits the same kernel alone
def reference_row(rows, member, arm):
    if member in QUANTUM and member in rows:
        return member, 'single-kernel row of the member'
    if member == 'rbf_g1' and 'rbf_scale' in rows:
        return 'rbf_scale', 'single-kernel row rbf_scale (the kernel rbf_g1, run_b.py:294)'
    if 'rbf_cv' in rows and rows['rbf_cv']['detail'] and list(json.loads(rows['rbf_cv']['detail'])) == [member]:
        return 'rbf_cv', 'row rbf_cv, whose own detail names the same width'
    for m in sorted(rows):
        if m != arm and m.endswith(('_cka_select', '_cv_select')) and rows[m]['detail'] and list(json.loads(rows[m]['detail'])) == [member]:
            return m, 'another selecting arm of the file with the same pick'
    return '', 'no row of the file fits the member alone'


def unit(fit_set, parts, model, label, ntag, draw, q, seed, arm):
    f = load(parts, model, label, q, ntag, draw, seed)
    if arm not in f['rows']:
        raise SystemExit('no row of %s in %s' % (arm, f['rel']))
    r = f['rows'][arm]
    sname, rule, w = weights_of(arm, r['detail'], f['rel'])
    kind = RULE_KIND[rule]
    th = {k: int(round(v * 1000)) for k, v in w.items()}          # stored weights in thousandths (exact integers)
    if kind == SEL:
        if not (len(th) == 1 and list(th.values()) == [1000]):
            raise SystemExit('selecting arm %s in %s does not name exactly one member with weight 1: %s' % (arm, f['rel'], r['detail']))
    elif not all(v >= 20 for v in th.values()):
        raise SystemExit('weighting arm %s in %s stores a weight below the storage threshold: %s' % (arm, f['rel'], r['detail']))
    tot = sum(th.values())
    qth = sum(v for k, v in th.items() if k in QUANTUM)
    cth = tot - qth
    resid = max(0, 1000 - tot)
    nq_unstored = sum(1 for k in SETS[sname] if k in QUANTUM and k not in th)
    upper = qth + min(resid, 20 * nq_unstored)
    pick = next(iter(th)) if kind == SEL else ''
    if kind == SEL:
        wclass = ''
    elif qth > 0:
        wclass = 'above 0.02'
    elif resid + 0.5 * len(th) < 10:
        wclass = 'zero or below 0.01'
    else:
        wclass = 'not resolved below 0.08'
    uid = f['rel'] + '|' + arm
    u = dict(unit_id=uid, fit_set=fit_set, parts=parts, file=os.path.basename(f['rel']), encoder_or_data=model, label=label, ntag=ntag, draw=draw, q=q, seed=seed, train_rows=r['ntrain'],
             test_rows=r['n_test'], arm=arm, member_set=sname, rule=rule, rule_kind=kind, detail_stored=r['detail'], members_stored=len(th), pick=pick,
             pick_class=('quantum' if pick in QUANTUM else 'classical') if kind == SEL else '',
             w_stored_sum='%.3f' % (tot / 1000), w_not_stored='%.3f' % (resid / 1000), w_quantum_stored='%.3f' % (qth / 1000), w_classical_stored='%.3f' % (cth / 1000),
             w_quantum_upper='%.3f' % (upper / 1000), w_quantum_renormalised='%.6f' % (qth / tot), quantum_weight_class=wclass, quantum_member_in_fit='yes' if qth > 0 else 'no',
             f1=r['f1'], auc=r['auc'])
    for m in QUANTUM + CLASSICAL:
        u['w_' + m] = ('%.3f' % (th.get(m, 0) / 1000)) if m in SETS[sname] else ''
    # check 4
    member = ''
    if kind == SEL:
        member, ck = pick, 'selected member'
    elif len(th) == 1 and tot == 1000:
        member, ck = next(iter(th)), 'weighting arm, one member holds the whole stored weight (1.000)'
    else:
        ck = 'none: the fitted kernel is a mixture of %d stored members%s' % (len(th), '' if resid == 0 else ' and %.3f not stored' % (resid / 1000)) if len(th) > 1 else \
             'none: one stored member with weight %.3f and %.3f not stored' % (tot / 1000, resid / 1000)
    fid = dict(unit_id=uid, fit_set=fit_set, arm=arm, rule_kind=kind, f1_stored=r['f1'], auc_stored=r['auc'], check_kind=ck, reference_row='', f1_reference='', auc_reference='',
               f1_difference='', auc_difference='', test_rows=r['n_test'], test_positives=r['test_pos'], auc_difference_in_pairs_of_test_rows='', check_result='not checkable from stored files',
               file_md5=f['md5'], md5_against_tracked_list=f['md5_status'], file_modified=f['modified'])
    if member:
        ref, how = reference_row(f['rows'], member, arm)
        fid['check_kind'] = ck + '; ' + how
        if ref:
            x = f['rows'][ref]
            df1, dauc = float(r['f1']) - float(x['f1']), float(r['auc']) - float(x['auc'])
            pos = int(float(r['test_pos']))
            pairs = pos * (int(float(r['n_test'])) - pos)            # an AUC is a count of ordered pairs (one positive, one negative test row) over this number
            fid.update(reference_row=ref, f1_reference=x['f1'], auc_reference=x['auc'], f1_difference=repr(df1), auc_difference=repr(dauc),
                       auc_difference_in_pairs_of_test_rows='%.3f of %d' % (dauc * pairs, pairs), check_result='identical' if df1 == 0 and dauc == 0 else 'differs')
    return u, fid


# ---------------------------------------------------------------- check 2: the stored lead of a cell, recomputed
def same(a, b):
    try:
        return float(a) == float(b)
    except ValueError:
        return a == b


def stored_row(t):
    sel = dict(kv.split('=', 1) for kv in t['stored_table_row'].split(';'))
    rows = [r for r in rd(os.path.join(HERE, '..', t['stored_table'])) if all(same(r[k], v) for k, v in sel.items())]
    if len(rows) != 1:
        raise SystemExit('%d rows of %s match %s' % (len(rows), t['stored_table'], t['stored_table_row']))
    return rows[0]


def md5_counts(files):
    st = [f['md5_status'] for f in files]
    return st.count('match'), st.count('differs') + st.count('not in the tracked list'), st.count('no tracked list for this folder')


def cell(t):
    lo, hi = (int(x) for x in t['unit_seeds'].split('-'))
    arm, cmp_, metric = t['quantum_arm'], t['comparator'], t['metric']
    per_seed, fa_all, fb_all = {}, {}, {}
    for q in t['unit_q'].split(';'):
        for s in range(lo, hi + 1):
            fa = load(t['arm_parts'], t['unit_model'], t['unit_label'], q, t['unit_ntag'], t['unit_draw'], s)
            fb = load(t['comparator_parts'], t['unit_model'], t['unit_label'], q, t['unit_ntag'], t['unit_draw'], s)
            if cmp_ not in fb['rows']:
                raise SystemExit('no row of %s in %s' % (cmp_, fb['rel']))
            per_seed.setdefault(s, []).append(float(fa['rows'][arm][metric]) - float(fb['rows'][cmp_][metric]))
            fa_all[fa['rel']] = fa
            fb_all[fb['rel']] = fb
    d = [sum(v) / len(v) for _, v in sorted(per_seed.items())]       # per seed the mean over the q cells, as the aggregation scripts do
    mean, wins = sum(d) / len(d), sum(1 for x in d if x > 0)
    r = stored_row(t)
    stored, n_st, w_st = float(r[t['stored_value_column']]), int(float(r['n_seeds'])), int(float(r['wins']))
    diff = mean - stored
    counts_ok = (n_st == len(d) and w_st == wins)
    res = 'exact' if abs(diff) <= TOL_EXACT and counts_ok else 'within tolerance' if abs(diff) <= TOL and counts_ok else 'not reproduced'
    am, ad, an = md5_counts(fa_all.values())
    bm, bd, bn = md5_counts(fb_all.values())
    return dict(cell_key=t['cell_key'], quantum_arm=arm, comparator=cmp_, metric=metric, stored_table=t['stored_table'], stored_table_row=t['stored_table_row'], lead_stored=repr(stored),
                lead_recomputed=repr(mean), lead_difference=repr(diff), seeds_stored=n_st, seeds_recomputed=len(d), wins_stored=w_st, wins_recomputed=wins, census_lead_main=t['census_lead_main'],
                census_difference=repr(mean - float(t['census_lead_main'])), lead_check=res, arm_parts=t['arm_parts'], arm_files=len(fa_all), arm_files_md5_match=am, arm_files_md5_differ=ad,
                arm_files_without_tracked_list=an, comparator_parts=t['comparator_parts'], comparator_files=len(fb_all), comparator_files_md5_match=bm, comparator_files_md5_differ=bd,
                comparator_files_without_tracked_list=bn)


# ---------------------------------------------------------------- check 3: the tracked weights of the source run, reproduced
def stored_weights():
    W = rd(os.path.join(SRC, 'weights_per_seed.csv'))
    mem = SETS['HB']
    groups = {}
    for r in W:
        q, seed, arm = int(float(r['q'])), int(float(r['seed'])), 'HB_' + r['rule']
        f = load('parts_b', r['model'], 'insurance', str(q), '0', '0', seed)
        _, rule, w = weights_of(arm, f['rows'][arm]['detail'], f['rel'])
        tot = sum(w.values())
        mine = {k: w.get(k, 0.0) / tot for k in mem}                    # renormalised as aggregate_weights.py does
        mine['quantum'] = sum(mine[k] for k in mem if k in QUANTUM)
        diff = max(abs(mine[k] - float(r[k])) for k in mem + ['quantum'])
        g = groups.setdefault((r['model'], q, arm), dict(n=0, ok=0, mx=0.0, pc=0, pi=0))
        g['n'] += 1
        g['ok'] += diff <= 1e-4
        g['mx'] = max(g['mx'], diff)
        if RULE_KIND[rule] == SEL:
            g['pc'] += 1
            g['pi'] += max(mem, key=lambda m: float(r[m])) == next(iter(w))
    return [dict(encoder=k[0], q=k[1], arm=k[2], rows_tracked=g['n'], rows_reproduced=g['ok'], largest_absolute_difference='%.2e' % g['mx'], picks_compared=g['pc'], picks_identical=g['pi'])
            for k, g in sorted(groups.items())], len(W)


def main():
    write = '--write-pins' in sys.argv[1:]
    start_pins(write)
    targets = rd(os.path.join(HERE, 'targets.csv'))
    wanted = {}
    for t in targets:
        lo, hi = (int(x) for x in t['unit_seeds'].split('-'))
        for q in t['unit_q'].split(';'):
            for s in range(lo, hi + 1):
                wanted[(t['fit_set'], int(q), s)] = (t['fit_set'], t['arm_parts'], t['unit_model'], t['unit_label'], t['unit_ntag'], t['unit_draw'], q, s, t['quantum_arm'])
    units, fids = [], []
    for k in sorted(wanted):
        u, fd = unit(*wanted[k])
        units.append(u)
        fids.append(fd)
    assert len({u['unit_id'] for u in units}) == len(units)
    cells = [cell(t) for t in targets]
    sw, n_sw = stored_weights()
    wr('picks_by_unit.csv', UNIT_COLS, units)
    wr('fidelity.csv', FID_COLS, fids)
    wr('fidelity_cells.csv', CELL_COLS, cells)
    wr('fidelity_stored_weights.csv', SW_COLS, sw)
    if write:
        write_pins()

    def count(rows, key):
        c = {}
        for r in rows:
            c[r[key]] = c.get(r[key], 0) + 1
        return dict(sorted(c.items()))
    print('units (fits of an arm): %d; part files read: %d' % (len(units), len(_FILES)))
    print('part files by checksum status:', count(list(_FILES.values()), 'md5_status'))
    print('check 1, units by file status:', count(fids, 'md5_against_tracked_list'))
    print('check 2, cells:', count(cells, 'lead_check'), '; largest absolute difference of a lead: %.3e' % max(abs(float(c['lead_difference'])) for c in cells))
    print('check 3: %d tracked rows, %d reproduced, picks %d of %d identical' % (n_sw, sum(g['rows_reproduced'] for g in sw), sum(g['picks_identical'] for g in sw), sum(g['picks_compared'] for g in sw)))
    for kind in (SEL, WGT):
        print('check 4, %s:' % kind, count([f for f in fids if f['rule_kind'] == kind], 'check_result'))
    print('units by rule kind:', count(units, 'rule_kind'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
