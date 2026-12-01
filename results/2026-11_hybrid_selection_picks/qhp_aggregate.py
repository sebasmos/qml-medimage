#!/usr/bin/env python3
"""qhp_aggregate.py: counts the picks and weights per target cell (reading rule of RUNBOOK.md section 7) and writes the report.

Reads targets.csv, picks_by_unit.csv, fidelity.csv, fidelity_cells.csv and fidelity_stored_weights.csv (all written by
qhp_targets.py and qhp_extract.py). Writes picks_by_cell.csv (one row per target cell, with the census cell_key),
picks_by_fit_set.csv (one row per set of fits and q, so that no fit is counted twice), README.md and paper_sentence.md.
Standard library only.
  python3 qhp_aggregate.py
"""
import csv
import gzip
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
SEL, WGT = 'selects one kernel', 'weights the kernels'
QUANTUM = ['fid_b1', 'fid_rule', 'fid_cv', 'fid_exp', 'pqk_med', 'pqk_rule', 'pqk_cv']
CLASSICAL = ['rbf_g0.25', 'rbf_g1', 'rbf_g4']
CELL_COLS = ['cell_key', 'candidate_cell', 'label_class', 'source_file', 'quantum_arm', 'comparator', 'encoder', 'data_or_label', 'cell', 'metric', 'selection_rule_kind', 'fit_set', 'q_cells',
             'seeds', 'fits', 'fits_with_a_quantum_member', 'fits_classical_only', 'picks', 'quantum_weight_mean', 'quantum_weight_min', 'quantum_weight_max', 'quantum_weight_mean_stored',
             'quantum_weight_mean_upper', 'fits_without_a_stored_quantum_member', 'of_these_zero_or_below_0.01', 'of_these_not_resolved_below_0.08', 'member_weights_mean', 'status',
             'lead_stored', 'lead_recomputed', 'lead_check', 'fits_file_checksum_match', 'fits_file_without_tracked_list', 'fits_file_checksum_differs', 'unit_checks_identical',
             'unit_checks_differ', 'unit_checks_not_checkable', 'picks_count']
SET_COLS = ['fit_set', 'parts', 'encoder_or_data', 'label', 'training_rows', 'arm', 'rule_kind', 'q', 'fits', 'fits_with_a_quantum_member', 'fits_classical_only', 'picks', 'quantum_weight_mean',
            'quantum_weight_min', 'quantum_weight_max', 'fits_without_a_stored_quantum_member', 'member_weights_mean', 'target_cells_that_pool_these_fits']


def rd(name):
    with open(os.path.join(HERE, name), newline='') as f:
        return list(csv.DictReader(f))


def wr(name, cols, rows):
    with open(os.path.join(HERE, name), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def picks_text(c):
    return '; '.join('%s: %d' % kv for kv in sorted(c.items(), key=lambda kv: (-kv[1], kv[0])))


def count_units(us, kind):
    """The reading rule on a list of fits of one arm."""
    n = len(us)
    withq = sum(u['quantum_member_in_fit'] == 'yes' for u in us)
    o = dict(fits=n, fits_with_a_quantum_member=withq, fits_classical_only=n - withq, picks='', quantum_weight_mean='', quantum_weight_min='', quantum_weight_max='',
             quantum_weight_mean_stored='', quantum_weight_mean_upper='', fits_without_a_stored_quantum_member='', member_weights_mean='')
    o['of_these_zero_or_below_0.01'] = o['of_these_not_resolved_below_0.08'] = ''
    if kind == SEL:
        assert withq == sum(u['pick_class'] == 'quantum' for u in us)
        o['picks'] = picks_text(Counter(u['pick'] for u in us))
        o['status'] = 'quantum member in every fit' if withq == n else 'classical in every fit' if withq == 0 else 'classical member in %d of %d fits' % (n - withq, n)
    else:
        w = [float(u['w_quantum_stored']) / float(u['w_stored_sum']) for u in us]      # stored weights renormalised to sum to 1 (the exact ratio, not the rounded column)
        none = [u for u in us if u['quantum_member_in_fit'] == 'no']
        zero = sum(u['quantum_weight_class'] == 'zero or below 0.01' for u in none)
        assert all(u['quantum_weight_class'] in ('zero or below 0.01', 'not resolved below 0.08') for u in none)
        members = [m for m in QUANTUM + CLASSICAL if us[0]['w_' + m] != '']
        o.update(quantum_weight_mean='%.4f' % (sum(w) / n), quantum_weight_min='%.3f' % min(w), quantum_weight_max='%.3f' % max(w),
                 quantum_weight_mean_stored='%.4f' % (sum(float(u['w_quantum_stored']) for u in us) / n), quantum_weight_mean_upper='%.4f' % (sum(float(u['w_quantum_upper']) for u in us) / n),
                 fits_without_a_stored_quantum_member=len(none), member_weights_mean='; '.join('%s: %.3f' % (m, sum(float(u['w_' + m]) for u in us) / n) for m in members))
        o['of_these_zero_or_below_0.01'], o['of_these_not_resolved_below_0.08'] = zero, len(none) - zero
        o['status'] = 'weight on the quantum members: mean %.3f, zero in %d of %d fits' % (sum(w) / n, len(none), n)
    return o


def md_table(head, rows):
    out = ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
    for r in rows:
        out.append('| ' + ' | '.join(str(x).replace('|', '/') for x in r) + ' |')
    return out


def short(src):
    return src.split('/', 1)[1]


def uniq(items):
    """Order kept; an entry that occurs for several cells (the same fits against another comparator or metric) is given once with the number of cells."""
    c = Counter(items)
    return ['%s (%d cells)' % (x, c[x]) if c[x] > 1 else x for x in dict.fromkeys(items)]


def describe(c):
    if c['selection_rule_kind'] == SEL:
        return c['picks']
    t = 'mean %.3f (min %s, max %s)' % (float(c['quantum_weight_mean']), c['quantum_weight_min'], c['quantum_weight_max'])
    k = int(c['fits_without_a_stored_quantum_member'])
    if k:
        t += '; no stored quantum member in %d fit%s' % (k, '' if k == 1 else 's')
        if int(c['of_these_not_resolved_below_0.08']):
            t += ' (%d of them not resolved)' % int(c['of_these_not_resolved_below_0.08'])
    return t


def have(name):
    return os.path.isfile(os.path.join(HERE, name))


def all_rows_section():
    """README section on every flagged row of the census (RUNBOOK.md, amendment 2, point 1), and two sentences for paper_sentence.md."""
    if not have('picks_by_row_all.csv'):
        return [], ''
    rows = rd('picks_by_row_all.csv')
    res = rd('resolution_by_source_file.csv')
    with gzip.open(os.path.join(HERE, 'picks_by_unit_all.csv.gz'), 'rt', newline='') as f:
        units = list(csv.DictReader(f))
    tot = res[-1]
    S = 'selecting arm: '
    W = 'weighting arm: '
    NOCOL = 'not resolvable: no column for the pick or the weights'
    cls = [S + 'quantum member in every fit', S + 'classical member in some fits', S + 'classical in every fit', W + 'every fit has a stored quantum member',
           W + 'some fits without a stored quantum member', W + 'no fit has a stored quantum member']
    chk = [c for c in res[0] if c.startswith('check 2: ')]
    other = [c for c in res[0] if c.startswith(('not resolvable', 'partly resolved')) and c != NOCOL]

    def n(r, c):
        return int(r.get(c) or 0)
    L = ['## Every flagged row of the census (amendment 2)', '',
         'The extended census table `lca_advantages_cells.csv.gz` flags %s rows with "pick or weight not stored": %s paired contrasts and %s pairings stored as means only, from %d source tables. '
         'A row is identified by its position in that table (`census_row`, data rows counted from 0) because `cell_key` repeats (%s distinct keys). Which fits a row pools is taken from the census\'s own '
         'map `lca_selection_sources.json`; every flagged row matched exactly one entry of it. Nothing was refitted to resolve a row.'
         % (format(len(rows), ','), format(sum(r['means_only'] != '1' for r in rows), ','), format(sum(r['means_only'] == '1' for r in rows), ','), len(res) - 1,
            format(len({r['cell_key'] for r in rows}), ',')), '',
         '**Resolved from stored part files: %s of %s rows. Not resolvable: %d rows**, all because the part files of their runs have no column for the pick or the weights: the stacking run '
         '(`stack_q1`, `stack_q025`: the logistic stack writes no coefficients) and the Q2SAR follow-up (`QMKL_alignf`, `QMKL3_alignf`: `parts_fd` holds metrics only). No row lacks a part file%s.'
         % (format(n(tot, 'rows_resolved_from_stored_part_files'), ','), format(len(rows), ','), n(tot, NOCOL),
            '' if not any(n(tot, c) for c in other) else '; other rows not resolved: ' + '; '.join('%s: %d' % (c, n(tot, c)) for c in other if n(tot, c))), '',
         'Status of the resolved rows (`picks_by_row_all.csv`, column `status_class`; one fit set feeds many rows, so these are counts of rows, not of fits):', '']
    blocks = (('all rows', rows), ('paired contrasts', [r for r in rows if r['means_only'] != '1']), ('pairings stored as means only', [r for r in rows if r['means_only'] == '1']))
    L += md_table(['Status'] + [b for b, _ in blocks], [[c] + [sum(r['status_class'] == c for r in rr) for _, rr in blocks] for c in cls + [NOCOL]] +
                  [['all'] + [len(rr) for _, rr in blocks]]) + ['']
    L += ['By source table (`resolution_by_source_file.csv`). S1 to S3: rows of a selecting arm with a quantum member in every fit, a classical member in some fits, classical in every fit. '
          'W1 to W3: rows of a weighting arm in which every fit, some fits, no fit has a stored quantum member. Check 2 is the stored value of the row recomputed from the part files by the generic rule.', '']
    L += md_table(['Source table', 'Rows', 'Means only', 'Resolved', 'Not resolvable', 'S1', 'S2', 'S3', 'W1', 'W2', 'W3'] + [c.replace('check 2: ', 'Check 2: ') for c in chk],
                  [[r['source_file'].replace('2026-11_', ''), r['rows'], r['means_only_rows'], r['rows_resolved_from_stored_part_files'], r['rows_not_resolved']] + [n(r, c) for c in cls] +
                   [n(r, c) for c in chk] for r in res]) + ['']
    arms = sorted({r['quantum_arm'] for r in rows})
    L += ['By arm:', '']
    L += md_table(['Arm', 'Rows', 'S1', 'S2', 'S3', 'W1', 'W2', 'W3', 'Not resolvable'],
                  [[a, sum(r['quantum_arm'] == a for r in rows)] + [sum(r['quantum_arm'] == a and r['status_class'] == c for r in rows) for c in cls + [NOCOL]] for a in arms]) + ['']
    us, uw = [u for u in units if u['rule_kind'] == SEL], [u for u in units if u['rule_kind'] == WGT]
    uq = sum(u['pick_class'] == 'quantum' for u in us)
    wn = [u for u in uw if u['quantum_member_in_fit'] == 'no']
    wmean = sum(float(u['w_quantum_stored']) / float(u['w_stored_sum']) for u in uw) / len(uw)
    md5 = Counter(u['md5_against_tracked_list'] for u in units)
    c4 = Counter((u['rule_kind'], u['check_result']) for u in units)
    L += ['Every fit once (`picks_by_unit_all.csv.gz`, `picks_by_fit_set_all.csv`): %s distinct fits of an arm in %s part files. Selecting arms (`cka_select`, `cv_select`): %s fits, the pick is a quantum '
          'member in %s (%.1f percent) and a classical RBF in %s. Weighting arms (`alignf`, the learned weights of L55, `cvgrid`): %s fits, mean weight on the quantum members %.3f, no stored quantum '
          'member in %s fits (%.1f percent; %d of them not resolved below 0.08).'
          % (format(len(units), ','), format(len({(u['parts'], u['file']) for u in units}), ','), format(len(us), ','), format(uq, ','), 100.0 * uq / len(us), format(len(us) - uq, ','),
             format(len(uw), ','), wmean, format(len(wn), ','), 100.0 * len(wn) / len(uw), sum(u['quantum_weight_class'] == 'not resolved below 0.08' for u in wn)), '',
          'Checks on these fits and rows. Check 1: %s fits are in `parts_b` files that match the tracked checksum list of the source run, %s are in folders without such a list; all files are in the pin list '
          '`part_files.md5`. Check 4: selecting arms %s fits identical to a row that fits the picked member alone, %s differ, %s have no such row in their file; weighting arms %s identical, %s differ '
          '(all of the kind explained by the refit below: one member stored with weight 1.0), %s mixtures not checkable. Check 2 (generic rule): %s; no row was recomputed and found different. '
          'The number of seeds found equals the census `n_seeds` in every resolved row.'
          % (format(md5['match'], ','), format(md5['no tracked list for this folder'], ','), format(c4[(SEL, 'identical')], ','), c4[(SEL, 'differs')], c4[(SEL, 'not checkable from stored files')],
             format(c4[(WGT, 'identical')], ','), c4[(WGT, 'differs')], format(c4[(WGT, 'not checkable from stored files')], ','),
             '; '.join('%s: %s rows' % (c.replace('check 2: ', ''), format(n(tot, c), ',')) for c in chk)), '']
    s3 = Counter((r['source_file'].split('/')[1], r['quantum_arm'], r['encoder'], r['cell']) for r in rows if r['status_class'] in (cls[2], cls[5]))
    if s3:
        L += ['Rows whose fits are classical throughout (S3, W3), by source table, arm, encoder and cell (number of rows): ' +
              '; '.join('%s %s %s %s (%d)' % (k + (v,)) for k, v in sorted(s3.items())) + '.', '']
    sent = ('Across all %s rows that the census flags for an unstored selection, the pick or the weights could be read for %s and not for %d (two runs that store neither). '
            'Among the resolved rows of selecting arms the selected kernel was a quantum member in every fit in %s, classical in part of the fits in %s and classical in every fit in %d; '
            'among those of weighting arms every fit had a stored weight on a quantum member in %s, part of the fits in %s and no fit in %d.'
            % (format(len(rows), ','), format(n(tot, 'rows_resolved_from_stored_part_files'), ','), n(tot, 'rows_not_resolved'), format(n(tot, cls[0]), ','), format(n(tot, cls[1]), ','), n(tot, cls[2]),
               format(n(tot, cls[3]), ','), format(n(tot, cls[4]), ','), n(tot, cls[5])))
    return L, sent


def refit_section(fid):
    """README section on the one refitted fit (RUNBOOK.md, amendment 2, point 2)."""
    if not have('refit.csv'):
        return []
    R = {r['method']: r for r in rd('refit.csv')}
    Wt = [r for r in rd('refit_weights.csv') if r['set'] == 'H7']
    unit = next(iter(R.values()))['unit']
    f = next(x for x in fid.values() if x['unit_id'].split('|')[0].endswith('res_%s.csv' % unit))
    pos = int(f['test_positives'])
    pairs = pos * (int(f['test_rows']) - pos)
    same = lambda k: sum(r[k] == 'yes' for r in R.values())
    d = sorted(round((float(r['auc_refit']) - float(r['auc_stored'])) * pairs) for r in R.values() if r['auc_identical'] == 'no')
    a, s = R['H7_alignf'], R['H7_cka_select']
    gap = lambda k: round((float(a[k]) - float(s[k])) * pairs)
    nz = [(r['member'], r['weight_unrounded']) for r in Wt if float(r['weight_unrounded']) > 0]
    sets_ok = all(r['storage_rule_gives_the_stored_detail'] == 'yes' for r in rd('refit_weights.csv'))
    armsame = sum(r['detail_identical'] == 'yes' or r['detail_stored'].split('"cv_auc"')[0] == r['detail_refit'].split('"cv_auc"')[0]
                  for m, r in R.items() if m.endswith(('_avg', '_cka_select', '_cv_select', '_alignf', '_cvgrid')))
    narm = sum(m.endswith(('_avg', '_cka_select', '_cv_select', '_alignf', '_cvgrid')) for m in R)
    return ['## Refit of the one fit that differs in check 4 (amendment 2)', '',
            'Job `QHP_refit` (`jobs_submitted.txt`): the stored `run_b.py`, imported unchanged, refitted the unit `%s` (all %d methods); a recorder around the stored `alignf_weights` kept the unrounded '
            'weights. `refit.csv`, `refit_weights.csv`.' % (unit, len(R)), '',
            '- **F1 and the number of predicted positives are reproduced exactly for %d of %d methods** (F1) and %d of %d (predicted positives), `H7_alignf` among them.'
            % (same('f1_identical'), len(R), sum(r['predicted_positives_stored'] == r['predicted_positives_refit'] for r in R.values()), len(R)),
            '- **AUC is reproduced exactly for %d of %d methods.** The other %d differ from the stored value by %d to %+d pairs of test rows (of %s pairs of one positive and one negative row); the '
            'refit ran on another node than the stored run, and differences of this size between nodes are known in this project. The picks and weights are the same: %d of the %d rows of selecting, '
            'weighting and averaging arms store the same members and weights (two grid arms differ only in the stored CV score).'
            % (same('auc_identical'), len(R), len(R) - same('auc_identical'), d[0], d[-1], format(pairs, ','), armsame, narm),
            '- **Unrounded weights of `H7_alignf`: %s; every other member exactly 0.** The stored entry `%s` is this vector under the storage rule (three decimals, members at or below 0.02 left out); '
            'the storage rule applied to the unrounded weights gives the stored entry for all four sets of the unit: %s.'
            % ('; '.join('`%s` %s' % x for x in nz), a['detail_stored'].replace('""', '"'), 'yes' if sets_ok else 'NO'),
            '- **So the fitted kernel was not the single member**, which is what check 4 assumed for this fit. In the refit `H7_alignf` differs from `H7_cka_select` (the same member fitted alone) by %d pairs '
            'in AUC with an identical F1; in the stored file by %d pairs.' % (gap('auc_refit'), gap('auc_stored')),
            '- **Reading under the rule fixed in the amendment before the job:** the F1 of `H7_alignf` is reproduced exactly; of the three conditions for "rounding explains the difference", two hold '
            '(the unrounded weight of `rbf_g0.25` is at least 0.9995 and below 1; another member has a weight above 0) and one does not: the refitted AUC of `H7_alignf` is %s against the stored %s '
            '(%+d pair), while that of `H7_cka_select` equals the stored one. By that rule the result is therefore "not established". What the refit does establish: the stored weight of 1.0 is a rounded '
            '0.9997, the fit is a mixture, and a mixture this close to the single member moves the AUC by 5 to 6 pairs. The one pair between the refit and the stored AUC is of the size of the node '
            'differences of the other methods of the same unit. Nothing further was run.'
            % ('%.6f' % float(a['auc_refit']), '%.6f' % float(a['auc_stored']), round((float(a['auc_refit']) - float(a['auc_stored'])) * pairs)), '']


def review_section():
    if not have('review_agreement.csv'):
        return ['## Recount by a fresh reviewer (amendment 2)', '', 'Not yet in the folder.', '']
    A = rd('review_agreement.csv')
    by = Counter((r['scope'], r['agrees']) for r in A)
    scopes = sorted({r['scope'] for r in A})
    no = [r for r in A if r['agrees'] != 'yes']
    L = ['## Recount by a fresh reviewer (amendment 2)', '',
         'A separate agent, given the runbook, `picks_by_unit.csv`, the census table and the part files, and told not to open the scripts, the README or the other tables of this folder, wrote '
         '`review_recount.py` and recomputed the per-cell table and the totals of the first report. Its comparison is `review_agreement.csv` (%s lines): %s.'
         % (format(len(A), ','), '; '.join('%s: %d agree, %d differ' % (s, by[(s, 'yes')], sum(v for (sc, ag), v in by.items() if sc == s and ag != 'yes')) for s in scopes)), '']
    nof = Counter((r['scope'], r['field']) for r in no)
    cells_all = {r['key'] for r in A if r['scope'] == 'cell' and r['key'] != 'all cells'}
    L += ['Every pick, every stored weight, every score, every count of fits, every mean, minimum and maximum of the weight on the quantum members, every status string and every total of the first '
          'report agree, for all %d cells and all 1,280 fits. The lines that differ are in secondary columns and in one figure of the runbook; none changes a count or a status:' % len(cells_all), '']
    L += md_table(['Scope', 'Field', 'Lines that differ'], [[s, f, v] for (s, f), v in sorted(nof.items())]) + ['']
    L += ['- `quantum_weight_mean_upper` (cells), `w_not_stored` and `w_quantum_upper` (fits): in 39 fits the rounded stored weights sum to 1.001. The reviewer applied section 4 (b) of the runbook as worded, '
          'which gives a weight not stored of -0.001 there; the tables put it at 0, a floor the runbook did not state (now amendment 3). With the floor the reviewer agrees in all 23 weighting cells.',
          '- `member_weights_mean` (cells): the tables give the mean of the stored weights of every member; the reviewer used the renormalised weights, which section 7 left open (now amendment 3). '
          'With stored weights it agrees in all 23 weighting cells.',
          '- totals: the runbook counts 19 distinct sets of fits, with a set defined without its q cells (the column `fit_set`). Counted as the sets of fits that the cells pool, there are 21, because the '
          'cells at q 64 to 256 pool a subset of the fits of the cells at q 4 to 256.',
          '- A point of wording from the reviewer: the status "zero in k of n fits" counts every fit without a stored quantum member. In the two Fashion-MNIST weighting cells 2 of the 59 such fits are '
          'not shown to be zero (their weight on the quantum members is between 0 and 0.015); the split is in the columns beside the status.',
          '- The reviewer did not check the checksums, the control with the tracked weights, check 4, anything of amendment 2, or whether the stored entry is the kernel that was fitted.', '']
    return L


def main():
    targets = rd('targets.csv')
    units = rd('picks_by_unit.csv')
    fid = {r['unit_id']: r for r in rd('fidelity.csv')}
    chk = {r['cell_key']: r for r in rd('fidelity_cells.csv')}
    sw = rd('fidelity_stored_weights.csv')
    assert len(fid) == len(units)
    by_set = {}
    for u in units:
        by_set.setdefault(u['fit_set'], []).append(u)

    # ------------------------------------------------------------ per cell
    cells, cell_units = [], {}
    for t in targets:
        lo, hi = (int(x) for x in t['unit_seeds'].split('-'))
        qs = [int(q) for q in t['unit_q'].split(';')]
        us = [u for u in by_set[t['fit_set']] if int(u['q']) in qs and lo <= int(u['seed']) <= hi]
        assert len(us) == int(t['units_expected']), t['cell_key']
        cell_units[t['cell_key']] = {u['unit_id'] for u in us}
        assert all(u['rule_kind'] == t['selection_rule_kind'] and u['arm'] == t['quantum_arm'] for u in us)
        o = count_units(us, t['selection_rule_kind'])
        f = [fid[u['unit_id']] for u in us]
        md5 = Counter(x['md5_against_tracked_list'] for x in f)
        res = Counter(x['check_result'] for x in f)
        c = chk[t['cell_key']]
        bad_md5 = md5['differs'] + md5['not in the tracked list']
        bad_sel = res['differs'] if t['selection_rule_kind'] == SEL else 0
        ok = c['lead_check'] in ('exact', 'within tolerance') and bad_md5 == 0 and bad_sel == 0
        note = ''
        if ok and res['differs']:
            note = ' (%d fit of the weighting arm differs in check 4 and is kept, RUNBOOK.md amendment 1)' % res['differs']
        cells.append(dict(cell_key=t['cell_key'], candidate_cell=t['candidate_cell'], label_class=t['label_class'], source_file=t['source_file'], quantum_arm=t['quantum_arm'],
                          comparator=t['comparator'], encoder=t['encoder'], data_or_label=t['data_or_label'], cell=t['cell'], metric=t['metric'], selection_rule_kind=t['selection_rule_kind'],
                          fit_set=t['fit_set'], q_cells=t['unit_q'], seeds=t['unit_seeds'], **o, lead_stored=c['lead_stored'], lead_recomputed=c['lead_recomputed'], lead_check=c['lead_check'],
                          fits_file_checksum_match=md5['match'], fits_file_without_tracked_list=md5['no tracked list for this folder'], fits_file_checksum_differs=bad_md5,
                          unit_checks_identical=res['identical'], unit_checks_differ=res['differs'], unit_checks_not_checkable=res['not checkable from stored files'],
                          picks_count=('yes' + note) if ok else 'no'))
    wr('picks_by_cell.csv', CELL_COLS, cells)

    # ------------------------------------------------------------ per set of fits and q (every fit once)
    sets = []
    for fs in sorted(by_set):
        us_all = by_set[fs]
        pooled_by = [t for t in targets if t['fit_set'] == fs]
        for q in sorted({int(u['q']) for u in us_all}):
            us = [u for u in us_all if int(u['q']) == q]
            o = count_units(us, us[0]['rule_kind'])
            n_cells = sum(1 for t in pooled_by if str(q) in t['unit_q'].split(';'))
            sets.append(dict(fit_set=fs, parts=us[0]['parts'], encoder_or_data=us[0]['encoder_or_data'], label=us[0]['label'],
                             training_rows='all' if us[0]['ntag'] == '0' else us[0]['ntag'], arm=us[0]['arm'], rule_kind=us[0]['rule_kind'], q=q,
                             **{k: o[k] for k in ('fits', 'fits_with_a_quantum_member', 'fits_classical_only', 'picks', 'quantum_weight_mean', 'quantum_weight_min', 'quantum_weight_max',
                                                  'fits_without_a_stored_quantum_member', 'member_weights_mean')}, target_cells_that_pool_these_fits=n_cells))
    wr('picks_by_fit_set.csv', SET_COLS, sets)

    # ------------------------------------------------------------ numbers of the report
    selc = [c for c in cells if c['selection_rule_kind'] == SEL]
    wgtc = [c for c in cells if c['selection_rule_kind'] == WGT]
    sel_every = [c for c in selc if c['status'] == 'quantum member in every fit']
    sel_none = [c for c in selc if c['status'] == 'classical in every fit']
    sel_some = [c for c in selc if c not in sel_every and c not in sel_none]
    wm = [float(c['quantum_weight_mean']) for c in wgtc]
    w_all = [c for c in wgtc if int(c['fits_without_a_stored_quantum_member']) == 0]
    w_some = [c for c in wgtc if int(c['fits_without_a_stored_quantum_member']) > 0]
    w_half = [c for c in wgtc if float(c['quantum_weight_mean']) > 0.5]
    usel = [u for u in units if u['rule_kind'] == SEL]
    uwgt = [u for u in units if u['rule_kind'] == WGT]
    usel_q = sum(u['pick_class'] == 'quantum' for u in usel)
    uw_none = [u for u in uwgt if u['quantum_member_in_fit'] == 'no']
    uw_nr = sum(u['quantum_weight_class'] == 'not resolved below 0.08' for u in uw_none)
    uw_mean = sum(float(u['w_quantum_stored']) / float(u['w_stored_sum']) for u in uwgt) / len(uwgt)
    fr = Counter((f['rule_kind'], f['check_result']) for f in fid.values())
    md5u = Counter(f['md5_against_tracked_list'] for f in fid.values())
    lead = Counter(c['lead_check'] for c in cells)
    worst = max(abs(float(chk[c['cell_key']]['lead_difference'])) for c in cells)
    differ = [f for f in fid.values() if f['check_result'] == 'differs']
    n_sw, ok_sw = sum(int(g['rows_tracked']) for g in sw), sum(int(g['rows_reproduced']) for g in sw)
    pk_sw, pi_sw = sum(int(g['picks_compared']) for g in sw), sum(int(g['picks_identical']) for g in sw)
    counted = sum(c['picks_count'].startswith('yes') for c in cells)
    real = [c for c in cells if c['label_class'] == 'real']
    public = [c for c in cells if c['label_class'] != 'real']

    def kn(c):
        return '%d of %d' % (int(c['fits_classical_only']), int(c['fits']))

    def where(c):
        cell = c['cell']
        if cell.startswith('label='):
            cell = 'q 4, 8, 12'
        elif cell.startswith('ntrain='):
            cell = cell.split('=', 1)[1] + ' training rows'
        else:
            cell = {'regime=q 4-256 pooled': 'q 4 to 256', 'regime=q 64-256': 'q 64 to 256', 'q64-256': 'q 64 to 256', 'q64': 'q 64'}[cell]
        return '%s, %s, %s' % (c['data_or_label'], c['encoder'], cell)

    sel_top = max(int(c['fits_classical_only']) / int(c['fits']) for c in selc)
    sel_top_cells = sorted({'%s: a classical RBF kernel in %s fits' % (where(c), kn(c)) for c in selc if int(c['fits_classical_only']) / int(c['fits']) == sel_top})
    w_low_cells = sorted({'%s: mean %.3f, no stored quantum member in %d of %d fits' % (where(c), float(c['quantum_weight_mean']), int(c['fits_without_a_stored_quantum_member']), int(c['fits']))
                          for c in wgtc if float(c['quantum_weight_mean']) == min(wm)})
    w_all_zero = [c for c in wgtc if int(c['fits_without_a_stored_quantum_member']) == int(c['fits'])]
    no_list = Counter(u['parts'] for u in units if fid[u['unit_id']]['md5_against_tracked_list'] == 'no tracked list for this folder')
    nr_units = [u for u in uw_none if u['quantum_weight_class'] == 'not resolved below 0.08']
    nr_lo = min([float(u['w_not_stored']) for u in nr_units] or [0.0])
    nr_hi = max([float(u['w_quantum_upper']) for u in nr_units] or [0.0])

    # ------------------------------------------------------------ README.md
    L = ['# Which kernel the hybrid arms selected: the 33 lead cells of the census without a tracked pick or weight', '',
         'Complete, 21 Nov 2026. Every pick and every weight is read from the stored part files of the source run (`results/2026-11_method_hybrid_kernels_pqk/`); nothing was refitted to obtain '
         'them. One fit was refitted afterwards as a check (one short CPU job). Plan, reading rule and checks: `RUNBOOK.md` (committed before the picks were read; amendments at its end). '
         'The first sections are about the 33 lead cells; the section "Every flagged row of the census" covers all 3,902 rows the census flags.', '',
         '## Outcome', '',
         'The census of stored contrasts (`results/2026-11_lead_census_all_runs/lca_lead_status.csv`) flags %d of its 78 lead cells with "pick or weight not stored": %d cells of an arm that selects '
         'one kernel (`H7_cka_select`, `HB_cka_select`) and %d of an arm that weights the kernels (`H7_alignf`, `HB_alignf`); %d on MIMIC-CXR labels and %d on Fashion-MNIST. '
         'The pick or the weights of all %d were found in stored files, for every one of their %s distinct fits.' % (len(cells), len(selc), len(wgtc), len(real), len(public), counted, format(len(units), ',')), '',
         '- **Arms that select one kernel, %d cells:** the selected kernel is a quantum member in every fit in %d cells; a classical RBF member in some fits in %d cells (%s); classical in every fit in %d cells. '
         'Over the %d distinct fits of these arms the pick is a quantum member in %d and a classical RBF in %d.'
         % (len(selc), len(sel_every), len(sel_some), '; '.join(uniq(['%s: %s' % (where(c), kn(c)) for c in sel_some])), len(sel_none), len(usel), usel_q, len(usel) - usel_q),
         '- **Arms that weight the kernels, %d cells:** the mean weight on the quantum members is between %.3f and %.3f over the cells; it is above one half in %d cells. In %d cells every fit has a stored '
         'quantum member (weight above 0.02); in %d cells some fits have none (%s). Over the %d distinct fits of these arms the mean weight on the quantum members is %.3f and %d fits have no stored '
         'quantum member (%d of them with a weight of zero or below 0.01, %d not resolved: between 0 and at most %.3f).'
         % (len(wgtc), min(wm), max(wm), len(w_half), len(w_all), len(w_some),
            '; '.join(uniq(['%s, %s: %d of %d' % (where(c), c['quantum_arm'], int(c['fits_without_a_stored_quantum_member']), int(c['fits'])) for c in w_some])),
            len(uwgt), uw_mean, len(uw_none), len(uw_none) - uw_nr, uw_nr, nr_hi),
         ('- **In no target cell is the selected kernel classical in every fit, and in no cell of a weighting arm are all fits without a quantum member.** '
          if not sel_none and not w_all_zero else
          '- **Cells whose selected kernel is classical in every fit: %d; cells of a weighting arm without a stored quantum member in every fit: %d.** ' % (len(sel_none), len(w_all_zero))) +
         'Largest share of classical picks among the selecting cells: %s. Lowest weight on the quantum members among the weighting cells: %s.' % ('; '.join(sel_top_cells), '; '.join(w_low_cells)), '',
         'This folder states what was selected. It does not say whether a cell is a lead: the census applies its own rule to `picks_by_cell.csv` (join on `cell_key`).', '',
         '## Where the picks were', '',
         'In the column `detail` of the per-seed part files `parts_b/`, `parts_b02/` and `parts_b01/` of the source folder. `run_b.py` writes there the member that the rule `cka_select` chose '
         '(`{"member": 1.0}`) and the weights of the rule `alignf` (rounded to three decimals, members at or below 0.02 left out). The part folders are on disk only (they are not in git), '
         'and the census reads tracked files, so it could not see them. The tracked table `weights_per_seed.csv` of the source run was written from the same column, for three arms of the main label.', '',
         'What a pick is: both rules are computed once per fit on the training rows of the split (the training Gram matrices and the training labels; no fold and no test row enters; run.py:116 to 119, '
         'run_b.py:147 to 156 and 313 to 314). `cka_select` takes the member with the largest centred alignment with the labels; `alignf` takes non-negative weights that sum to 1.', '',
         'Member sets: `H7` = `fid_b1`, `fid_rule`, `pqk_med`, `pqk_rule` (quantum) and `rbf_g0.25`, `rbf_g1`, `rbf_g4` (classical); `HB` = `fid_cv`, `fid_exp`, `pqk_cv`, `pqk_rule` (quantum) and the same '
         'three RBF kernels.', '']

    head = ['Source table', 'Label', 'Encoder', 'Cell', 'Metric', 'Arm', 'Comparator', 'Fits', 'Picks (number of fits), or weight on the quantum members', 'Status']

    def line(c):
        return [short(c['source_file']), c['data_or_label'], c['encoder'], c['cell'], c['metric'], c['quantum_arm'], c['comparator'], c['fits'], describe(c), c['status']]
    cand = [c for c in cells if c['candidate_cell'] == 'yes']
    L += ['## The candidate cells', '',
          'Of the 16 candidate cells of the census (`lca_lead_candidates.csv`), %d are targets. The other 6 are cells of arms that neither select nor weight and carry no flag: three of `fid_cv` '
          '(one kernel, tuned), one of the plain kernel of the finite-shot sweep, and two of `HB_avg` (plain average: every member has weight 1/7 by the rule, so the quantum members hold 4/7 in every fit).' % len(cand), '']
    L += md_table(head, [line(c) for c in cand]) + ['']
    L += ['## All %d target cells' % len(cells), '',
          'One line per cell, in the order of the census table (`picks_by_cell.csv` has all columns). Several cells pool the same fits against different comparators or in a different metric, '
          'so their picks are the same; the table after this one counts every fit once.', '']
    L += md_table(['No'] + head, [[i + 1] + line(c) for i, c in enumerate(cells)]) + ['']
    L += ['Status by cell: ' + '; '.join('%s: %d' % kv for kv in sorted(Counter(c['status'] if c['selection_rule_kind'] == SEL else 'weighting arm, every fit has a stored quantum member'
                                                                              if int(c['fits_without_a_stored_quantum_member']) == 0 else 'weighting arm, some fits without a stored quantum member'
                                                                              for c in cells).items())) + '.', '']
    L += ['## By set of fits and q (every fit once; `picks_by_fit_set.csv`)', '',
          '%d sets of fits, %d rows, %s fits. For a weighting arm the last column gives the mean stored weight of every member.' % (len(by_set), len(sets), format(len(units), ',')), '']
    L += md_table(['Part folder', 'Data or encoder', 'Label', 'Training rows', 'Arm', 'q', 'Fits', 'With a quantum member', 'Picks (number of fits)', 'Weight on the quantum members: mean (min, max)',
                   'Mean stored weight by member'],
                  [[s['parts'], s['encoder_or_data'], s['label'], s['training_rows'], s['arm'], s['q'], s['fits'], s['fits_with_a_quantum_member'], s['picks'],
                    '' if s['rule_kind'] == SEL else '%.3f (%s, %s)' % (float(s['quantum_weight_mean']), s['quantum_weight_min'], s['quantum_weight_max']), s['member_weights_mean']] for s in sets]) + ['']

    extra, sentence_all = all_rows_section()
    L += extra
    L += ['## Checks on the 33 lead cells (RUNBOOK.md section 6)', '',
          '1. **Files unchanged.** %d of the %s fits are in files of `parts_b`, and every one of these files has the checksum of the tracked list `parts_r4_checksums.md5` (11 Nov 2026); none differs. '
          'The other %d fits are in %s, which have no tracked list: for them check 2 is the only link to the tracked tables.'
          % (md5u['match'], format(len(units), ','), md5u['no tracked list for this folder'], ' and '.join('`%s` (%d)' % kv for kv in sorted(no_list.items()))),
          '2. **The stored lead is reproduced.** For %d of %d cells the lead recomputed from the part files of the arm and of the comparator equals the row of the tracked source table (%s; largest absolute '
          'difference of a mean %.1e; the number of seeds and of seeds won is equal in every cell). `fidelity_cells.csv`.'
          % (lead['exact'] + lead['within tolerance'], len(cells), '; '.join('%s: %d' % kv for kv in sorted(lead.items())), worst),
          '3. **The tracked picks are reproduced.** The reader reproduces %d of the %d rows of the tracked table `weights_per_seed.csv` of the source run (every weight within 1e-4), and the same member '
          'in %d of %d fits of its two selecting arms. `fidelity_stored_weights.csv`.' % (ok_sw, n_sw, pi_sw, pk_sw),
          '4. **The stored pick is the kernel that was fitted.** Selecting arms: in %d of %d fits the F1 and the AUC of the arm are identical to those of another row of the same file that fits the selected '
          'member alone (differs: %d). Weighting arms: %d fits put the whole stored weight on one member; %d of them have scores identical to that member alone and %d differs; the other %d fits are '
          'mixtures of several members that no other row fits, so their stored weights cannot be checked against a score without a rerun. `fidelity.csv`.'
          % (fr[(SEL, 'identical')], len(usel), fr[(SEL, 'differs')], fr[(WGT, 'identical')] + fr[(WGT, 'differs')], fr[(WGT, 'identical')], fr[(WGT, 'differs')],
             fr[(WGT, 'not checkable from stored files')]), '']
    L += refit_section(fid)
    if have('part_files.md5'):
        with open(os.path.join(HERE, 'part_files.md5')) as f:
            pins = [line.rstrip('\n').split('  ', 1)[1] for line in f]
        pf = Counter(p.split('/')[1] for p in pins)
        L += ['## Pin list of the part files (amendment 2)', '',
              '`part_files.md5` holds the md5 and the name of the %s part files that the tables of this folder rest on (arms and comparators, lead cells and all flagged rows; no content): %s. '
              '`qhp_extract.py` and `qhp_all_rows.py` hash every listed file again before they read anything and stop on a file that is read and is not in the list with the same hash. '
              'From `results/`: `md5sum -c --quiet 2026-11_hybrid_selection_picks/part_files.md5`.'
              % (format(len(pins), ','), ', '.join('`%s` %s' % (k, format(v, ',')) for k, v in sorted(pf.items()))), '']
    L += review_section()
    L += ['## What did not go as the runbook said', '']
    if differ:
        for f in differ:
            L += ['- Check 4, weighting arm: one fit differs (`%s`). Its stored weights are `%s`, its F1 is identical to that of the same member fitted alone (row `%s`), and its AUC differs by %s '
                  '(%s pairs of test rows). The stored weight is rounded to three decimals, so up to 0.0005 can sit on other members and the fitted kernel need not be the single member exactly; '
                  'the check as written in the runbook did not allow for this. The fit is kept in the counts (it is a fit without a quantum member; leaving it out would move its cells toward the '
                  'quantum members): RUNBOOK.md, amendment 1. It is pooled by %d cells (%s); without it each would have one fit less and one fit less without a stored quantum member.'
                  % (f['unit_id'], next(u['detail_stored'] for u in units if u['unit_id'] == f['unit_id']), f['reference_row'], '%.6f' % float(f['auc_difference']), f['auc_difference_in_pairs_of_test_rows'],
                     len([c for c in cells if f['unit_id'] in cell_units[c['cell_key']]]),
                     '; '.join(sorted({'%s, %s: %d fits, %d without a stored quantum member' % (where(c), c['quantum_arm'], int(c['fits']), int(c['fits_without_a_stored_quantum_member']))
                                       for c in cells if f['unit_id'] in cell_units[c['cell_key']]})))]
    else:
        L += ['- Nothing in the checks.']
    L += ['- The runbook planned for a rerun of the selection step with a smoke stage and a per-unit recomputation of the score. Since the picks are stored, none of this was run; the four checks above '
          'take the place of the recomputation (RUNBOOK.md, section 2). One fit was refitted later as a check, on instruction (amendment 2, section above).',
          '- The rule fixed for reading the refit asked for the stored AUC to be reproduced exactly. It was not (one pair of test rows), so by that rule the explanation by rounding is "not established", '
          'although the unrounded weights show the rounding directly. Both are stated in the refit section; the rule was not changed after the fact.',
          '- All flagged rows went into a second target file, `targets_all.csv`, not into `targets.csv` as the instruction said, so that the tables of the lead cells stay byte for byte as committed.',
          '- Check 2 for all flagged rows first left 182 rows "not reproduced": the generic rule took the comparator from the wrong folder for two tables (`c12_contrasts.csv` refits its C7t sets, '
          '`l55_cells.csv` compares with the stored `rbf_cv` of `parts_b`) and cannot apply to the subgroup table `s18_cells.csv`. With the comparator folders corrected no recomputed row differs; '
          'the subgroup rows are reported as not recomputed.',
          '- The first run of the recount over all flagged rows disagreed on 92 rows of the training sizes 100 and 200: the recount had ignored the column `draw` and read draws 1 to 4 of the same seeds. '
          'The fault was in the recount, not in the tables; it now keeps draw 0, as the census rows do.', '']
    L += ['## Limits and what was not verified', '',
          '- Nothing was recomputed. That the stored entry is the kernel that was fitted rests on the code (the entry is written from the vector that forms the kernel) and on check 4. For the %d '
          'mixtures of the weighting arms there is no check of the weights beyond the code and checks 1 to 3.' % fr[(WGT, 'not checkable from stored files')],
          '- Stored `alignf` weights are rounded to three decimals and members at or below 0.02 are not stored. `picks_by_unit.csv` gives per fit the stored weight of the quantum members (a lower bound), '
          'the weight that is not stored, and the upper bound. The means in the tables use the stored weights renormalised to sum to 1, as `weights_per_seed.csv` and the census do. '
          '%d fits have no stored quantum member and a weight not stored of %.3f to %.3f: their weight on the quantum members is between 0 and that value, not resolved further.' % (uw_nr, nr_lo, nr_hi),
          '- `parts_b02` and `parts_b01` have no tracked checksums (check 1). Their files are tied to the tracked tables by check 2 only, which reproduces the mean, the number of seeds and the number of '
          'seeds won of each cell, not every single score.',
          '- The picks of the comparators (the classical sets C7, C7t, C12, C7m) are in the same part files and are not tabulated here.',
          '- For the rows beyond the lead cells, the link between a census row and its fits is the census map plus check 2. Check 2 could not be run for the subgroup table `s18_cells.csv` (scores store) '
          'and for means-only pairings whose comparator or metric is not in the part files; for `b_means.csv` it holds only to the four decimals of the stored means.',
          '- The 160 rows of the stacking run and of the Q2SAR follow-up cannot be resolved from any stored file; resolving them would need refits, which were not made.',
          '- `qhp_recount.py` was written separately from the main scripts, with its own way of finding the fits, by the same author; the recount of the lead cells by a fresh reviewer is in '
          '`review_recount.py`. The reviewer did not recount the rows beyond the lead cells.', '']
    L += ['## Files', '',
          '- `RUNBOOK.md`: plan, reading rule, checks, amendment.',
          '- `qhp_targets.py`, `targets.csv`: the 33 target cells from the census and the fits each one pools.',
          '- `qhp_extract.py`: reads the part files; writes `picks_by_unit.csv` (%s rows, one per fit of an arm: pick or stored weights of every member, bounds, stored F1 and AUC), `fidelity.csv` (checks 1 and 4 '
          'per fit), `fidelity_cells.csv` (check 2), `fidelity_stored_weights.csv` (check 3).' % format(len(units), ','),
          '- `qhp_aggregate.py`: writes `picks_by_cell.csv` (one row per target cell, with the census `cell_key`), `picks_by_fit_set.csv`, this file and `paper_sentence.md`.',
          '- `qhp_recount.py`, `recount_check.csv`: recount from the part files and from `picks_by_unit.csv`, compared value by value with `picks_by_cell.csv`.',
          '- `qhp_targets_all.py`, `targets_all.csv`, `qhp_all_rows.py`: every flagged row of the census; `picks_by_row_all.csv` (one row per census row, with `census_row` and `cell_key`), '
          '`picks_by_fit_set_all.csv`, `picks_by_unit_all.csv.gz`, `resolution_by_source_file.csv`; `recount_check_all.csv` (second part of `qhp_recount.py`).',
          '- `qhp_refit.py`, `qhp_refit.sbatch`, `refit.csv`, `refit_weights.csv`: the one refitted fit.',
          '- `part_files.md5`: pin list of the part files.',
          '- `review_recount.py`, `review_agreement.csv`: recount by a fresh reviewer, as it wrote them.',
          '- `REPRODUCE.md`, `jobs_submitted.txt` (one job of 44 seconds on 4 CPUs), `checksums.md5`.', '',
          'Tracked tables hold aggregates only: per fit the name of the selected kernel, the kernel weights and the test scores of the fit. No row-level value is read or written.', '']
    text = '\n'.join(L)
    assert chr(0x2014) not in text and chr(0x2013) not in text
    with open(os.path.join(HERE, 'README.md'), 'w', encoding='utf-8') as f:
        f.write(text)

    # ------------------------------------------------------------ paper_sentence.md
    def largest_share(cs):
        c = max(cs, key=lambda c: int(c['fits_without_a_stored_quantum_member']) / int(c['fits']))
        return (int(c['fits_without_a_stored_quantum_member']), int(c['fits']))

    some_lo = min(int(c['fits_classical_only']) / int(c['fits']) for c in sel_some) if sel_some else 0
    some_hi = max(int(c['fits_classical_only']) / int(c['fits']) for c in sel_some) if sel_some else 0
    S = ['# Sentences for the text', '',
         'Written by `qhp_aggregate.py` from `picks_by_cell.csv`; every number is in that table.', '',
         'For %d lead cells of hybrid arms the stored tables did not say which kernel entered the model; we read the selection of every fit from the per-seed files of the run (%s fits). '
         'In the %d cells of the arm that selects one kernel by its alignment with the training labels, the selected kernel was a quantum member in every fit in %d cells and a classical RBF kernel in '
         '%.0f to %.0f percent of the fits in the other %d; in no cell was it classical in every fit. '
         'In the %d cells of the arm that weights the kernels by alignment, the quantum members carried a mean weight of %.2f to %.2f (above one half in %d cells); %d cells contained fits with no weight '
         'on a quantum member above the storage threshold of 0.02, in at most %d of %d fits on Fashion-MNIST and in at most %d of %d on a MIMIC-CXR label.'
         % (len(cells), format(len(units), ','), len(selc), len(sel_every), 100 * some_lo, 100 * some_hi, len(sel_some), len(wgtc), min(wm), max(wm), len(w_half), len(w_some),
            *(largest_share([c for c in wgtc if c['label_class'] != 'real']) + largest_share([c for c in wgtc if c['label_class'] == 'real']))), '',
         'Note for whoever uses the sentences: they describe what was selected, not whether the cells are leads; the selecting cells with a classical pick in part of the fits are %s.'
         % '; '.join(uniq(['%s (%s)' % (where(c), kn(c)) for c in sel_some])), ''] + ([sentence_all, ''] if sentence_all else [])
    text = '\n'.join(S)
    assert chr(0x2014) not in text and chr(0x2013) not in text
    with open(os.path.join(HERE, 'paper_sentence.md'), 'w', encoding='utf-8') as f:
        f.write(text)

    print('cells: %d (selecting %d, weighting %d); picks count in %d' % (len(cells), len(selc), len(wgtc), counted))
    print('selecting cells: quantum in every fit %d; classical in some fits %d; classical in every fit %d' % (len(sel_every), len(sel_some), len(sel_none)))
    print('weighting cells: mean weight on the quantum members %.3f to %.3f; cells with a fit without a stored quantum member: %d' % (min(wm), max(wm), len(w_some)))
    print('distinct fits: selecting %d (quantum pick %d), weighting %d (mean weight %.3f, without a stored quantum member %d, not resolved %d)' % (len(usel), usel_q, len(uwgt), uw_mean, len(uw_none), uw_nr))
    for c in cells:
        print('  %-18s %-16s %-17s %-22s %-3s %-13s %-14s %s' % (short(c['source_file']), c['data_or_label'], c['encoder'], c['cell'], c['metric'], c['quantum_arm'], c['comparator'], c['status']))
    return 0


if __name__ == '__main__':
    sys.exit(main())
