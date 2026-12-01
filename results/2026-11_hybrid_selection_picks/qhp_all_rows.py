#!/usr/bin/env python3
"""qhp_all_rows.py: the pick or the weights behind EVERY flagged row of the census (RUNBOOK.md, amendment 2, point 1).

Reads targets_all.csv (written by qhp_targets_all.py) and the stored part files; refits nothing. Writes next to this script:
  picks_by_unit_all.csv.gz       one row per fit of an arm: pick or stored weights, bounds, scores, file check, check 4
  picks_by_row_all.csv           one row per flagged census row (census_row and cell_key for the join): resolution, counts, status, check 2
  picks_by_fit_set_all.csv       one row per set of fits and q: every fit once
  resolution_by_source_file.csv  per source table: rows resolved and not, with the reason, and the statuses of the resolved rows

The pin list part_files.md5 is verified before anything is read (qhp_extract.py holds the functions); --write-pins adds the
files read here to the list instead. Standard library only.
  python3 qhp_all_rows.py [--write-pins]
"""
import sys
sys.dont_write_bytecode = True
import csv  # noqa: E402
import gzip  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
from collections import Counter  # noqa: E402

import qhp_extract as X  # noqa: E402

HERE = X.HERE
SEL, WGT = X.SEL, X.WGT
MEM = X.QUANTUM + X.CLASSICAL
STD = re.compile(r'^res_(.+?)_q(\d+)_(.+)_([a-z]+(?:-f\d+)?)_n(\d+)_d(\d+)_s(\d+)\.csv$')
ARMT = re.compile(r'^res_(fair|null|pca|rand)_(.+)_q(\d+)_s(\d+)\.csv$')
CMPT = re.compile(r'^res_(.+?)_q(\d+)_(.+)_n(\d+)_d(\d+)_s(\d+)\.csv$')          # parts_c12, parts_c7m, parts_b01b_*: no planted tag in the name
UNIT_COLS = (['unit_id', 'parts', 'file', 'encoder_or_data', 'label', 'planted_tag', 'ntag', 'q', 'seed', 'train_rows', 'arm', 'rule', 'rule_kind', 'detail_stored', 'members_stored', 'pick',
              'pick_class'] + ['w_' + m for m in MEM] + ['w_stored_sum', 'w_not_stored', 'w_quantum_stored', 'w_quantum_upper', 'quantum_weight_class', 'quantum_member_in_fit', 'f1', 'auc',
                                                          'md5_against_tracked_list', 'check_kind', 'reference_row', 'check_result'])
ROW_COLS = ['census_row', 'cell_key', 'means_only', 'source_file', 'reader', 'protocol', 'data_or_label', 'encoder', 'cell', 'quantum_arm', 'comparator', 'metric', 'rule_kind', 'census_fit_set',
            'fit_sets', 'q_cells', 'resolution', 'census_n_seeds', 'seeds_found', 'fits', 'fits_with_a_quantum_member', 'fits_classical_only', 'picks', 'quantum_weight_mean', 'quantum_weight_min',
            'quantum_weight_max', 'fits_without_a_stored_quantum_member', 'of_these_zero_or_below_0.01', 'of_these_not_resolved_below_0.08', 'status', 'status_class', 'census_delta',
            'delta_recomputed', 'lead_check', 'fits_file_checksum_match', 'fits_file_without_tracked_list', 'unit_checks_identical', 'unit_checks_differ', 'unit_checks_not_checkable']
SET_COLS = ['fit_set', 'parts', 'encoder_or_data', 'label', 'planted_tag', 'training_rows', 'arm', 'rule_kind', 'q', 'fits', 'fits_with_a_quantum_member', 'fits_classical_only', 'picks',
            'quantum_weight_mean', 'quantum_weight_min', 'quantum_weight_max', 'fits_without_a_stored_quantum_member', 'member_weights_mean', 'census_rows_that_pool_these_fits']
RULE_KIND = {'cka_select': SEL, 'cv_select': SEL, 'alignf': WGT, 'cvgrid': WGT}
LIST, FILES, UNITS = {}, {}, {}


def rd(name):
    with open(os.path.join(HERE, name), newline='') as f:
        return list(csv.DictReader(f))


def wr(name, cols, rows):
    with open(os.path.join(HERE, name), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def listing(parts, template):
    """The result files of a part folder by what their names say: {key: {seed: file name}}."""
    if (parts, template) not in LIST:
        d, folder = {}, os.path.join(X.SRC, parts)
        for fn in (sorted(os.listdir(folder)) if os.path.isdir(folder) else []):
            if template == 'std' and STD.match(fn):
                m = STD.match(fn)
                d.setdefault((m.group(1), int(m.group(2)), m.group(3), m.group(4), m.group(5), m.group(6)), {})[int(m.group(7))] = fn
            elif template == 'arm' and ARMT.match(fn):
                m = ARMT.match(fn)
                d.setdefault((m.group(2), int(m.group(3)), m.group(1)), {})[int(m.group(4))] = fn
            elif template == 'cmp' and CMPT.match(fn):
                m = CMPT.match(fn)
                d.setdefault((m.group(1), int(m.group(2)), m.group(3), m.group(4), m.group(5)), {})[int(m.group(6))] = fn
        LIST[(parts, template)] = d
    return LIST[(parts, template)]


def load(parts, fname, model, q, seed):
    if (parts, fname) in FILES:
        return FILES[(parts, fname)]
    raw = open(os.path.join(X.SRC, parts, fname), 'rb').read()
    by = {}
    for r in csv.DictReader(io.StringIO(raw.decode('utf-8'), newline='')):
        if r['method'] in by:
            raise SystemExit('two rows of %s in %s/%s' % (r['method'], parts, fname))
        if not (r['model'] == model and int(float(r['q'])) == q and int(float(r['seed'])) == seed):
            raise SystemExit('columns of %s/%s do not agree with its name' % (parts, fname))
        by[r['method']] = r
    md5 = hashlib.md5(raw).hexdigest()
    rel = parts + '/' + fname
    st = 'no tracked list for this folder' if parts not in X.TRACKED_FOLDERS else 'not in the tracked list' if rel not in X.TRACKED else 'match' if X.TRACKED[rel] == md5 else 'differs'
    X.pin_check(X.SRCNAME + '/' + rel, md5)
    FILES[(parts, fname)] = dict(rows=by, md5_status=st, rel=rel)
    return FILES[(parts, fname)]


def unit(g, q, seed, fname, method):
    """One fit of an arm, read once and kept. Returns None if the file has no detail entry of the arm."""
    uid = '%s/%s|%s' % (g['parts'], fname, method)
    if uid in UNITS:
        return UNITS[uid]
    f = load(g['parts'], fname, g['model'], q, seed)
    r = f['rows'].get(method)
    if r is None or not r.get('detail'):
        UNITS[uid] = None
        return None
    if r.get('label', g['label']) != g['label'] or (g['template'] == 'std' and r.get('planted', 'none') != g['ptag'].split('-')[0]):
        raise SystemExit('label or planted column of %s does not agree with its name' % f['rel'])
    sname, rule = method.split('_', 1)
    kind = RULE_KIND[rule]
    d = json.loads(r['detail'])
    w = dict(zip(d['groups'], d['weights'])) if rule == 'cvgrid' else d
    w = {k: float(v) for k, v in w.items()}
    for k in w:
        if k not in X.SETS[sname]:
            raise SystemExit('member %s of %s in %s is not in the set %s' % (k, method, f['rel'], sname))
    th = {k: int(round(v * 1000)) for k, v in w.items() if v > 0}
    if kind == SEL and not (len(th) == 1 and list(th.values()) == [1000]):
        raise SystemExit('selecting arm %s in %s does not name exactly one member with weight 1' % (method, f['rel']))
    if rule == 'alignf' and not all(v >= 20 for v in th.values()):
        raise SystemExit('weighting arm %s in %s stores a weight below the storage threshold' % (method, f['rel']))
    if rule == 'cvgrid' and not (sum(th.values()) == 1000 and all(v % 250 == 0 for v in th.values())):
        raise SystemExit('grid weights of %s in %s are not on the grid' % (method, f['rel']))
    tot = sum(th.values())
    qth = sum(v for k, v in th.items() if k in X.QUANTUM)
    resid = max(0, 1000 - tot)
    members = d['groups'] if rule == 'cvgrid' else X.SETS[sname]
    upper = qth + min(resid, 20 * sum(1 for k in members if k in X.QUANTUM and k not in th))
    pick = next(iter(th)) if kind == SEL else ''
    wclass = '' if kind == SEL else 'above 0.02' if qth > 0 else 'zero or below 0.01' if resid + 0.5 * len(th) < 10 else 'not resolved below 0.08'
    u = dict(unit_id=uid, parts=g['parts'], file=fname, encoder_or_data=g['model'], label=g['label'], planted_tag=g['ptag'], ntag=g['ntag'], q=q, seed=seed, train_rows=r.get('ntrain', ''),
             arm=method, rule=rule, rule_kind=kind, detail_stored=r['detail'], members_stored=len(th), pick=pick, pick_class=('quantum' if pick in X.QUANTUM else 'classical') if kind == SEL else '',
             w_stored_sum='%.3f' % (tot / 1000), w_not_stored='%.3f' % (resid / 1000), w_quantum_stored='%.3f' % (qth / 1000), w_quantum_upper='%.3f' % (upper / 1000), quantum_weight_class=wclass,
             quantum_member_in_fit='yes' if qth > 0 else 'no', f1=r.get('f1', ''), auc=r.get('auc', ''), md5_against_tracked_list=f['md5_status'], reference_row='',
             check_result='not checkable from stored files')
    for m in MEM:
        u['w_' + m] = ('%.3f' % (th.get(m, 0) / 1000)) if m in members else ''
    # check 4: another row of the same file that fits the same kernel alone
    if len(th) == 1 and tot == 1000:
        member = next(iter(th))
        ref, how = X.reference_row(f['rows'], member, method)
        u['check_kind'] = ('selected member; ' if kind == SEL else 'weighting arm, one member holds the whole stored weight; ') + how
        if ref:
            x = f['rows'][ref]
            same = all(float(r[k]) == float(x[k]) for k in ('f1', 'auc') if r.get(k) not in (None, '') and x.get(k) not in (None, ''))
            u.update(reference_row=ref, check_result='identical' if same else 'differs')
    else:
        u['check_kind'] = 'none: the fitted kernel is a mixture'
    u['_tot'], u['_qth'] = tot, qth
    UNITS[uid] = u
    return u


def reading(us, kind):
    """The reading rule of RUNBOOK.md section 7 on a list of fits of one arm."""
    n = len(us)
    withq = sum(u['_qth'] > 0 for u in us)
    o = dict(fits=n, fits_with_a_quantum_member=withq, fits_classical_only=n - withq, picks='', quantum_weight_mean='', quantum_weight_min='', quantum_weight_max='',
             fits_without_a_stored_quantum_member='', member_weights_mean='')
    o['of_these_zero_or_below_0.01'] = o['of_these_not_resolved_below_0.08'] = ''
    if kind == SEL:
        c = Counter(u['pick'] for u in us)
        o['picks'] = '; '.join('%s: %d' % kv for kv in sorted(c.items(), key=lambda kv: (-kv[1], kv[0])))
        o['status'] = 'quantum member in every fit' if withq == n else 'classical in every fit' if withq == 0 else 'classical member in %d of %d fits' % (n - withq, n)
        o['status_class'] = 'selecting arm: ' + ('quantum member in every fit' if withq == n else 'classical in every fit' if withq == 0 else 'classical member in some fits')
    else:
        w = [u['_qth'] / u['_tot'] for u in us]
        none = [u for u in us if u['_qth'] == 0]
        zero = sum(u['quantum_weight_class'] == 'zero or below 0.01' for u in none)
        mem = [m for m in MEM if us[0]['w_' + m] != '']
        o.update(quantum_weight_mean='%.4f' % (sum(w) / n), quantum_weight_min='%.3f' % min(w), quantum_weight_max='%.3f' % max(w), fits_without_a_stored_quantum_member=len(none),
                 member_weights_mean='; '.join('%s: %.3f' % (m, sum(float(u['w_' + m]) for u in us) / n) for m in mem))
        o['of_these_zero_or_below_0.01'], o['of_these_not_resolved_below_0.08'] = zero, len(none) - zero
        o['status'] = 'weight on the quantum members: mean %.3f, zero in %d of %d fits' % (sum(w) / n, len(none), n)
        o['status_class'] = 'weighting arm: ' + ('every fit has a stored quantum member' if not none else 'no fit has a stored quantum member' if len(none) == n
                                                 else 'some fits without a stored quantum member')
    return o


def resolve(gs):
    parts, template, model, label, ptag, ntag, draw, qs = gs.split('|')
    qs = [int(q) for q in qs.split(',')]
    L = listing(parts, template)
    per_q = {q: L.get((model, q, label.replace(' ', '_'), ptag, ntag, draw) if template == 'std' else (model, q, ptag), {}) for q in qs}
    common = sorted(set.intersection(*[set(v) for v in per_q.values()]))
    return dict(parts=parts, template=template, model=model, label=label, ptag=ptag, ntag=ntag, draw=draw, qs=qs, seeds=common,
                fits=[(q, s, per_q[q][s]) for q in qs for s in common])


def comparator_value(t, g, q, s, fname, metric):
    """The score of the comparator of a row for one fit, or None if it is not a row of the part files (generic rule of check 2)."""
    c = t['comparator_method']
    if t['comparator_parts']:
        if t['comparator_parts'] in ('parts_c12', 'parts_c7m', 'parts_b01b_c12', 'parts_b01b_c7m'):
            fn = listing(t['comparator_parts'], 'cmp').get((g['model'], q, g['label'].replace(' ', '_'), g['ntag'], g['draw']), {}).get(s)
        else:
            fn = listing(t['comparator_parts'], 'std').get((g['model'], q, g['label'].replace(' ', '_'), g['ptag'], g['ntag'], g['draw']), {}).get(s)
        if fn is None:
            return None
        rows = load(t['comparator_parts'], fn, g['model'], q, s)['rows']
    else:
        rows = load(g['parts'], fname, g['model'], q, s)['rows']
    v = rows.get(c, {}).get(metric)
    return float(v) if v not in (None, '') else None


def main():
    write = '--write-pins' in sys.argv[1:]
    X.start_pins(write)
    targets = rd('targets_all.csv')
    rows, pooled = [], Counter()
    for t in targets:
        o = dict(census_row=t['census_row'], cell_key=t['cell_key'], means_only=t['means_only'], source_file=t['source_file'], reader=t['reader'], protocol=t['protocol'],
                 data_or_label=t['data_or_label'], encoder=t['encoder'], cell=t['cell'], quantum_arm=t['quantum_arm'], comparator=t['comparator'], metric=t['metric'], rule_kind=t['census_rule_kind'],
                 census_fit_set=t['census_fit_set'], census_n_seeds=t['census_n_seeds'], census_delta=t['census_delta'], lead_check='', status='', status_class=t['plan'])
        if t['plan'] != 'part files':
            o['resolution'] = t['plan']
            rows.append(o)
            continue
        groups = [resolve(g) for g in t['groups'].split(' ;; ')]
        method = t['arm_method']
        fits = [(g, q, s, fn) for g in groups for (q, s, fn) in g['fits']]
        us = [unit(g, q, s, fn, method) for g, q, s, fn in fits]
        got = [u for u in us if u is not None]
        o.update(fit_sets=' ;; '.join('|'.join([g['parts'], g['model'], g['label'], g['ptag'], 'n' + g['ntag'], method]) for g in groups), q_cells=';'.join(str(q) for q in groups[0]['qs']),
                 seeds_found=sum(len(g['seeds']) for g in groups))
        if not fits:
            o['resolution'] = o['status_class'] = 'not resolvable: no part file'
        elif not got:
            o['resolution'] = o['status_class'] = 'not resolvable: no detail entry of the arm in the part files'
        elif len(got) < len(us):
            o['resolution'] = o['status_class'] = 'partly resolved: %d of %d fits have a detail entry' % (len(got), len(us))
        else:
            kind = got[0]['rule_kind']
            o.update(reading(got, kind))
            o.pop('member_weights_mean')
            o.update(resolution='resolved', rule_kind=kind, fits_file_checksum_match=sum(u['md5_against_tracked_list'] == 'match' for u in got),
                     fits_file_without_tracked_list=sum(u['md5_against_tracked_list'] == 'no tracked list for this folder' for u in got),
                     unit_checks_identical=sum(u['check_result'] == 'identical' for u in got), unit_checks_differ=sum(u['check_result'] == 'differs' for u in got),
                     unit_checks_not_checkable=sum(u['check_result'] == 'not checkable from stored files' for u in got))
            for g in groups:
                for q in g['qs']:
                    pooled[('|'.join([g['parts'], g['model'], g['label'], g['ptag'], 'n' + g['ntag'], method]), q)] += 1
            # check 2 by the generic rule
            metric, per_seed, missing = t['metric'], {}, False
            for (g, q, s, fn), u in zip(fits, got):
                if t['check2'] != 'generic':
                    break
                a = load(g['parts'], fn, g['model'], q, s)['rows'][method].get(metric)
                b = comparator_value(t, g, q, s, fn, metric)
                if a in (None, '') or b is None:
                    missing = True
                    break
                per_seed.setdefault((g['model'], s), []).append(float(a) - b)
            if t['check2'] != 'generic':
                o['lead_check'] = 'not recomputed: ' + t['check2'].split(': ', 1)[1].split(' (')[0].split(',')[0]
            elif missing:
                o['lead_check'] = 'not recomputed: the comparator or the metric is not in the part files'
            else:
                d = [sum(v) / len(v) for _, v in sorted(per_seed.items())]
                mean = sum(d) / len(d)
                diff = abs(mean - float(t['census_delta']))
                o['delta_recomputed'] = repr(mean)
                o['lead_check'] = ('exact' if diff <= 1e-12 else 'within tolerance' if diff <= 1e-9 else 'within the rounding of the stored means' if diff <= 1.0001e-4 and t['means_only'] == '1'
                                   else 'not reproduced by the generic rule')
        rows.append(o)
    wr('picks_by_row_all.csv', ROW_COLS, rows)

    units = sorted((u for u in UNITS.values() if u is not None), key=lambda u: (u['parts'], u['encoder_or_data'], u['label'], u['planted_tag'], int(u['ntag']), u['arm'], u['q'], u['seed']))
    buf = io.StringIO(newline='')
    w = csv.DictWriter(buf, fieldnames=UNIT_COLS, lineterminator='\n', extrasaction='ignore')
    w.writeheader()
    w.writerows(units)
    with open(os.path.join(HERE, 'picks_by_unit_all.csv.gz'), 'wb') as f:
        with gzip.GzipFile(filename='', mode='wb', fileobj=f, mtime=0) as z:
            z.write(buf.getvalue().encode('utf-8'))

    sets = {}
    for u in units:
        sets.setdefault(('|'.join([u['parts'], u['encoder_or_data'], u['label'], u['planted_tag'], 'n' + u['ntag'], u['arm']]), u['q']), []).append(u)
    srows = []
    for (fs, q), us in sorted(sets.items()):
        o = reading(us, us[0]['rule_kind'])
        srows.append(dict(fit_set=fs, parts=us[0]['parts'], encoder_or_data=us[0]['encoder_or_data'], label=us[0]['label'], planted_tag=us[0]['planted_tag'],
                          training_rows='all' if us[0]['ntag'] == '0' else us[0]['ntag'], arm=us[0]['arm'], rule_kind=us[0]['rule_kind'], q=q,
                          **{k: o[k] for k in ('fits', 'fits_with_a_quantum_member', 'fits_classical_only', 'picks', 'quantum_weight_mean', 'quantum_weight_min', 'quantum_weight_max',
                                               'fits_without_a_stored_quantum_member', 'member_weights_mean')}, census_rows_that_pool_these_fits=pooled.get((fs, q), 0)))
    wr('picks_by_fit_set_all.csv', SET_COLS, srows)

    classes = sorted({r['status_class'] for r in rows})
    checks = sorted({r['lead_check'] for r in rows if r['lead_check']})
    by = {}
    for r in rows:
        k = by.setdefault(r['source_file'], Counter())
        k['rows'] += 1
        k['paired' if r['means_only'] != '1' else 'means only'] += 1
        k['resolved' if r['resolution'] == 'resolved' else 'not resolved'] += 1
        k['class:' + r['status_class']] += 1
        if r['lead_check']:
            k['check:' + r['lead_check']] += 1
        if r['resolution'] == 'resolved' and str(r['seeds_found']) != str(r['census_n_seeds']):
            k['seeds differ'] += 1
    res = [dict(source_file=sf, rows=k['rows'], paired_rows=k['paired'], means_only_rows=k['means only'], rows_resolved_from_stored_part_files=k['resolved'], rows_not_resolved=k['not resolved'],
                **{c: k['class:' + c] for c in classes}, **{'check 2: ' + c: k['check:' + c] for c in checks}, rows_whose_seeds_differ_from_the_census_n_seeds=k['seeds differ'])
           for sf, k in sorted(by.items())]
    tot = dict(source_file='all')
    for c in res[0]:
        if c != 'source_file':
            tot[c] = sum(r[c] for r in res)
    wr('resolution_by_source_file.csv', list(res[0]), res + [tot])
    if write:
        X.write_pins()
    print('flagged rows: %d; resolved from stored part files: %d; not resolved: %d' % (len(rows), tot['rows_resolved_from_stored_part_files'], tot['rows_not_resolved']))
    for c in classes:
        print('  %-70s %5d' % (c, tot[c]))
    for c in checks:
        print('  check 2: %-61s %5d' % (c, tot['check 2: ' + c]))
    print('distinct fits of an arm: %d in %d part files; file check: %s; check 4: %s' % (len(units), len(FILES), dict(Counter(u['md5_against_tracked_list'] for u in units)),
                                                                                    dict(Counter((u['rule_kind'], u['check_result']) for u in units))))
    print('rows whose number of seeds differs from the census n_seeds: %d' % tot['rows_whose_seeds_differ_from_the_census_n_seeds'])
    return 0


if __name__ == '__main__':
    sys.exit(main())
