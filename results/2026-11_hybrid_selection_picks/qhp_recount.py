#!/usr/bin/env python3
"""qhp_recount.py: recount of picks_by_cell.csv, written separately from qhp_targets.py, qhp_extract.py and qhp_aggregate.py
(nothing is imported from them and targets.csv is not read).

It starts from the census table itself, finds the fits of each target cell by filtering the columns of ALL part files of
the arm's folder (encoder, label, planted, draw, training rows, q) the way the aggregation scripts of the source run
filter them, instead of building file names, applies the reading rule of RUNBOOK.md (sections 4 and 7) to the stored
`detail` of those rows, and compares the result field by field with picks_by_cell.csv and fit by fit with
picks_by_unit.csv. Writes recount_check.csv and exits with status 1 on any disagreement.

Second part (RUNBOOK.md, amendment 2): every flagged census row. All result files of every part folder named in
picks_by_row_all.csv are read again and filtered by their columns; every row is recounted from the fits that its columns
fit_sets and q_cells name, and compared with picks_by_row_all.csv; every fit is compared with picks_by_unit_all.csv.gz.
Writes recount_check_all.csv (agreement per source table).

Standard library only.
  python3 qhp_recount.py
"""
import collections
import csv
import glob
import gzip
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
SOURCE = os.path.join(RES, '2026-11_method_hybrid_kernels_pqk')
ARMS = ('H7_alignf', 'H7_cka_select', 'HB_alignf', 'HB_cka_select')


def table(path):
    with open(path, newline='') as fh:
        return list(csv.DictReader(fh))


def arm_rows(folder):
    """Every row of one of the four arms in every result file of a part folder."""
    out = []
    for path in sorted(glob.glob(os.path.join(SOURCE, folder, 'res_*.csv'))):
        for r in table(path):
            if r['method'] in ARMS:
                r['_file'] = os.path.basename(path)
                r['_folder'] = folder
                out.append(r)
    return out


def is_quantum(name):
    if name.startswith(('fid_', 'pqk_')):
        return True
    if name.startswith('rbf_'):
        return False
    raise SystemExit('member of unknown kind: ' + name)


def folder_of(cell):
    t = cell['source_file'].rsplit('/', 1)[1]
    if t == 'b02_contrasts.csv':
        return 'parts_b02'
    if t in ('b01_cells.csv', 'b01b_cells.csv'):
        return 'parts_b01'
    return 'parts_b'


def wanted(cell):
    """A predicate on part-file rows: the fits of the arm that the cell pools."""
    arm, lab, enc, what = cell['quantum_arm'], cell['data_or_label'], cell['encoder'], cell['cell']
    if lab == 'fashion-mnist':
        lab, enc = 'public', 'fmnist_coat_pullover'
    base = lambda r: r['method'] == arm and r['model'] == enc and r['label'] == lab and r['planted'] == 'none' and int(float(r['draw'])) == 0

    if what == 'regime=q 4-256 pooled':                # main label, all training rows, every q
        return lambda r: base(r) and int(float(r['ntrain'])) >= 1800
    if what == 'regime=q 64-256':
        return lambda r: base(r) and int(float(r['ntrain'])) >= 1800 and int(float(r['q'])) >= 64
    if what.startswith('ntrain='):                     # training subsample of that many rows
        n = int(what[7:])
        return lambda r: base(r) and int(float(r['ntrain'])) == n
    if what == 'label=' + cell['data_or_label']:       # a finding label at q 4, 8, 12 (the folder holds no other q for it)
        return base
    if what == 'q64-256':                              # a finding label at q 64, 128, 256 (the folder holds no other q for it)
        return lambda r: base(r) and int(float(r['q'])) in (64, 128, 256)
    if what == 'q64':
        return lambda r: base(r) and int(float(r['q'])) == 64
    raise SystemExit('cell not understood: ' + what)


def read_rule(rows, kind):
    n = len(rows)
    res = {'fits': n}
    per_fit = []
    for r in rows:
        w = {k: float(v) for k, v in json.loads(r['detail']).items()}
        qsum = sum(v for k, v in w.items() if is_quantum(k))
        per_fit.append((r, w, qsum))
    res['fits_with_a_quantum_member'] = sum(1 for _, _, s in per_fit if s > 0)
    res['fits_classical_only'] = n - res['fits_with_a_quantum_member']
    if kind == 'selects one kernel':
        names = []
        for r, w, _ in per_fit:
            if len(w) != 1 or list(w.values()) != [1.0]:
                raise SystemExit('not one member with weight 1: ' + r['_file'])
            names.append(next(iter(w)))
        c = collections.Counter(names)
        res['picks'] = '; '.join('%s: %d' % (k, c[k]) for k in sorted(c, key=lambda k: (-c[k], k)))
        k = res['fits_classical_only']
        res['status'] = 'quantum member in every fit' if k == 0 else 'classical in every fit' if k == n else 'classical member in %d of %d fits' % (k, n)
    else:
        shares = [s / sum(w.values()) for _, w, s in per_fit]
        none = [(r, w) for r, w, s in per_fit if s == 0]
        small = 0
        for r, w in none:
            left = max(0.0, 1.0 - sum(w.values()))
            if left + 0.0005 * len(w) < 0.01 - 1e-12:
                small += 1
        res.update({'picks': '', 'quantum_weight_mean': '%.4f' % (sum(shares) / n), 'quantum_weight_min': '%.3f' % min(shares), 'quantum_weight_max': '%.3f' % max(shares),
                    'fits_without_a_stored_quantum_member': str(len(none)), 'of_these_zero_or_below_0.01': str(small), 'of_these_not_resolved_below_0.08': str(len(none) - small),
                    'status': 'weight on the quantum members: mean %.3f, zero in %d of %d fits' % (sum(shares) / n, len(none), n)})
    return res, per_fit


def stored_weights(method, detail):
    d = json.loads(detail)
    w = dict(zip(d['groups'], d['weights'])) if method.endswith('_cvgrid') else d
    return {k: float(v) for k, v in w.items() if float(v) > 0}


def tag_of(r):
    """The planted tag and the size tag that the file name of a fit carries, rebuilt from its columns."""
    planted = r.get('planted', '') or ''
    ptag = planted
    if planted not in ('', 'none') and abs(float(r['flip']) - 0.10) > 1e-9:
        ptag = '%s-f%d' % (planted, int(round(100 * float(r['flip']))))
    n = int(float(r['ntrain']))
    return ptag, ('n%d' % n if n in (100, 200, 283, 400, 600) else 'n0')


def all_rows():
    path = os.path.join(HERE, 'picks_by_row_all.csv')
    if not os.path.isfile(path):
        return 0
    rows = table(path)
    with gzip.open(os.path.join(HERE, 'picks_by_unit_all.csv.gz'), 'rt', newline='') as fh:
        units = {r['unit_id']: r for r in csv.DictReader(fh)}
    folders = sorted({fs.split('|')[0] for r in rows for fs in r['fit_sets'].split(' ;; ') if fs})
    fits = collections.defaultdict(dict)                  # (folder, model, label, planted tag, size tag, method, q) -> {seed: part-file row}
    for folder in folders:
        for path in sorted(glob.glob(os.path.join(SOURCE, folder, 'res_*.csv'))):
            for r in table(path):
                if int(float(r.get('draw') or 0)) != 0:           # every flagged row pools the training subsample of draw 0 (parts_b also holds draws 1 to 4 at 100 and 200 rows)
                    continue
                if r['method'].startswith(('H7_', 'HB_')) and r['method'].endswith(('_alignf', '_cka_select', '_cv_select', '_cvgrid')) and r.get('detail'):
                    if 'arm' in r and 'planted' not in r:         # files of L56b and L56c: one arm per folder, all training rows
                        ptag, ntag = r['arm'], 'n0'
                    else:
                        ptag, ntag = tag_of(r)
                    r['_uid'] = '%s/%s|%s' % (folder, os.path.basename(path), r['method'])
                    fits[(folder, r['model'], r['label'], ptag, ntag, r['method'], int(float(r['q'])))][int(float(r['seed']))] = r
    per_file = collections.defaultdict(lambda: [0, 0, 0, 0])      # rows, rows recounted, rows that agree, fits that differ
    seen, bad = set(), 0
    for row in rows:
        k = per_file[row['source_file']]
        k[0] += 1
        if row['resolution'] != 'resolved':
            continue
        chosen = []
        for fs in row['fit_sets'].split(' ;; '):
            folder, model, label, ptag, ntag, method = fs.split('|')
            per_q = [fits.get((folder, model, label, ptag, ntag, method, int(q)), {}) for q in row['q_cells'].split(';')]
            common = set.intersection(*[set(d) for d in per_q])
            chosen += [d[s] for d in per_q for s in sorted(common)]
        kind = 'selects one kernel' if chosen and chosen[0]['method'].endswith(('_cka_select', '_cv_select')) else 'weights the kernels'
        n = len(chosen)
        ws = [stored_weights(r['method'], r['detail']) for r in chosen]
        qs = [sum(v for m, v in w.items() if is_quantum(m)) for w in ws]
        mine = {'fits': n, 'fits_with_a_quantum_member': sum(q > 0 for q in qs), 'fits_classical_only': sum(q == 0 for q in qs)}
        if kind == 'selects one kernel':
            c = collections.Counter(next(iter(w)) for w in ws)
            mine['picks'] = '; '.join('%s: %d' % (m, c[m]) for m in sorted(c, key=lambda m: (-c[m], m)))
            cl = mine['fits_classical_only']
            mine['status'] = 'quantum member in every fit' if cl == 0 else 'classical in every fit' if cl == n else 'classical member in %d of %d fits' % (cl, n)
        elif n:
            sh = [q / sum(w.values()) for q, w in zip(qs, ws)]
            none = [w for q, w in zip(qs, ws) if q == 0]
            small = sum(1 for w in none if max(0.0, 1.0 - sum(w.values())) + 0.0005 * len(w) < 0.01 - 1e-12)
            mine.update({'quantum_weight_mean': '%.4f' % (sum(sh) / n), 'quantum_weight_min': '%.3f' % min(sh), 'quantum_weight_max': '%.3f' % max(sh),
                         'fits_without_a_stored_quantum_member': str(len(none)), 'of_these_zero_or_below_0.01': str(small), 'of_these_not_resolved_below_0.08': str(len(none) - small),
                         'status': 'weight on the quantum members: mean %.3f, zero in %d of %d fits' % (sum(sh) / n, len(none), n)})
        diff = [f for f, v in mine.items() if str(v) != str(row.get(f))] + ([] if kind == row['rule_kind'] else ['rule_kind'])
        ud = 0
        for r, w, q in zip(chosen, ws, qs):
            seen.add(r['_uid'])
            u = units.get(r['_uid'])
            ok = (u is not None and u['detail_stored'] == r['detail'] and u['auc'] == r.get('auc', '') and u['f1'] == r.get('f1', '') and abs(float(u['w_quantum_stored']) - q) < 1e-9
                  and (kind != 'selects one kernel' or u['pick'] == next(iter(w))))
            ud += not ok
        k[1] += 1
        k[2] += not diff and not ud
        k[3] += ud
        bad += bool(diff or ud)
        if (diff or ud) and bad <= 12:
            print('  differs: census row %s (%s, %s, %s, %s): fields %s; fits that differ %d; recounted %s' % (row['census_row'], row['source_file'].split('/')[1], row['encoder'], row['cell'],
                                                                                                      row['quantum_arm'], diff, ud, {f: mine[f] for f in diff if f in mine}))
    extra = len(set(units) - seen)
    with open(os.path.join(HERE, 'recount_check_all.csv'), 'w', newline='') as fh:
        w = csv.writer(fh, lineterminator='\n')
        w.writerow(['source_file', 'flagged_rows', 'rows_recounted', 'rows_that_agree', 'fits_that_differ_from_picks_by_unit_all'])
        for sf in sorted(per_file):
            w.writerow([sf] + per_file[sf])
        w.writerow(['all'] + [sum(v[i] for v in per_file.values()) for i in range(4)])
    print('RECOUNT, all flagged rows: %d rows, %d recounted from %d part-file rows of the arms, %d agree with picks_by_row_all.csv; distinct fits compared with picks_by_unit_all.csv.gz: %d of %d; disagreements: %d'
          % (len(rows), sum(v[1] for v in per_file.values()), sum(len(v) for v in fits.values()), sum(v[2] for v in per_file.values()), len(seen), len(units), bad + (1 if extra else 0)))
    return bad + (1 if extra else 0)


def main():
    census = [r for r in table(os.path.join(RES, '2026-11_lead_census_all_runs', 'lca_lead_status.csv')) if r['selection_flag'] == 'pick or weight not stored']
    by_cell = {r['cell_key']: r for r in table(os.path.join(HERE, 'picks_by_cell.csv'))}
    by_unit = {r['unit_id']: r for r in table(os.path.join(HERE, 'picks_by_unit.csv'))}
    pool = {}
    report, bad, seen_units = [], 0, set()
    if set(by_cell) != {r['cell_key'] for r in census}:
        print('RECOUNT: the cells of picks_by_cell.csv are not the flagged cells of the census table')
        bad += 1
    for cell in census:
        folder = folder_of(cell)
        if folder not in pool:
            pool[folder] = arm_rows(folder)
        rows = [r for r in pool[folder] if wanted(cell)(r)]
        seeds = int(cell['seeds'])
        per_q = collections.defaultdict(list)
        for r in rows:
            per_q[int(float(r['q']))].append(int(float(r['seed'])))
        if not rows or any(sorted(v) != list(range(seeds)) for v in per_q.values()):
            print('RECOUNT: the fits of this cell are not one per seed and q: ' + cell['cell_key'])
            bad += 1
            continue
        mine, per_fit = read_rule(rows, cell['selection_rule_kind'])
        theirs = by_cell.get(cell['cell_key'], {})
        diff = [k for k, v in mine.items() if str(v) != str(theirs.get(k))]
        if ';'.join(str(q) for q in sorted(per_q)) != theirs.get('q_cells'):
            diff.append('q_cells')
        # fit by fit against picks_by_unit.csv
        udiff = 0
        for r, w, qsum in per_fit:
            uid = '%s/%s|%s' % (folder, r['_file'], r['method'])
            seen_units.add(uid)
            u = by_unit.get(uid)
            if u is None:
                udiff += 1
                continue
            same = (u['f1'] == r['f1'] and u['auc'] == r['auc'] and u['detail_stored'] == r['detail'] and int(u['q']) == int(float(r['q'])) and int(u['seed']) == int(float(r['seed']))
                    and u['train_rows'] == r['ntrain'] and u['label'] == r['label'] and u['encoder_or_data'] == r['model'])
            for k, v in w.items():
                same = same and u['w_' + k] != '' and abs(float(u['w_' + k]) - v) < 1e-9
            same = same and abs(sum(float(u[c]) for c in u if c.startswith('w_') and c[2:] in ('fid_b1', 'fid_rule', 'fid_cv', 'fid_exp', 'pqk_med', 'pqk_rule', 'pqk_cv', 'rbf_g0.25', 'rbf_g1', 'rbf_g4') and u[c] != '')
                                - sum(w.values())) < 1e-9
            same = same and abs(float(u['w_quantum_stored']) - qsum) < 1e-9 and (u['quantum_member_in_fit'] == 'yes') == (qsum > 0)
            if cell['selection_rule_kind'] == 'selects one kernel':
                same = same and u['pick'] == next(iter(w)) and (u['pick_class'] == 'quantum') == is_quantum(next(iter(w)))
            udiff += not same
        ok = not diff and not udiff
        bad += not ok
        report.append({'cell_key': cell['cell_key'], 'quantum_arm': cell['quantum_arm'], 'fits_found': len(rows), 'q_cells_found': ';'.join(str(q) for q in sorted(per_q)),
                       'fields_compared': len(mine) + 1, 'fields_that_differ': '; '.join(diff), 'fits_compared_with_picks_by_unit': len(per_fit), 'fits_that_differ': udiff,
                       'status_recounted': mine['status'], 'result': 'agrees' if ok else 'DIFFERS'})
    extra = set(by_unit) - seen_units
    if extra:
        print('RECOUNT: %d rows of picks_by_unit.csv belong to no cell' % len(extra))
        bad += 1
    with open(os.path.join(HERE, 'recount_check.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(report[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(report)
    print('RECOUNT: %d cells recounted from %d part-file rows of the arms; %d agree with picks_by_cell.csv; %d distinct fits compared with picks_by_unit.csv (%d rows); disagreements: %d'
          % (len(report), sum(len(v) for v in pool.values()), sum(r['result'] == 'agrees' for r in report), len(seen_units), len(by_unit), bad))
    bad += all_rows()
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
