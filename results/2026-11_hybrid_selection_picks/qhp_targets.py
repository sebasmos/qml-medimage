#!/usr/bin/env python3
"""qhp_targets.py: the target cells of this folder and the fits behind each of them.

Reads the census table results/2026-11_lead_census_all_runs/lca_lead_status.csv (rows whose selection_flag is
"pick or weight not stored") and lca_lead_candidates.csv, and writes targets.csv next to this script: one row per
target cell with the census cell_key and, from the aggregation scripts of the source run
(results/2026-11_method_hybrid_kernels_pqk), the part folder, label, size, q cells and seeds of the fits of the
hybrid arm that the cell pools, the part folder of its comparator and the row of the stored table that holds its lead.

Standard library only. Reads no result of the arms: the picks are read by qhp_extract.py.
  python3 qhp_targets.py
"""
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CENSUS = os.path.join(HERE, '..', '2026-11_lead_census_all_runs')
SRC = '2026-11_method_hybrid_kernels_pqk'
FLAG = 'pick or weight not stored'
COLS = ['cell_key', 'candidate_cell', 'label_class', 'source_file', 'quantum_arm', 'comparator', 'encoder', 'data_or_label', 'cell', 'metric', 'selection_rule_kind', 'census_seeds',
        'census_lead_main', 'fit_set', 'arm_parts', 'unit_model', 'unit_label', 'unit_ntag', 'unit_draw', 'unit_q', 'unit_seeds', 'units_expected', 'comparator_parts', 'stored_table',
        'stored_table_row', 'stored_value_column', 'aggregated_by']


def rd(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def fits_of(row):
    """Which fits of the arm a census cell pools, read from the aggregation script that wrote its source table."""
    sf = row['source_file']
    assert sf.startswith(SRC + '/'), sf
    t = sf.split('/', 1)[1]
    cell, lab, enc = row['cell'], row['data_or_label'], row['encoder']
    a, b, m = row['quantum_arm'], row['comparator'], row['metric']
    u = dict(arm_parts='parts_b', unit_model=enc, unit_label=lab, unit_ntag='0', unit_draw='0', unit_seeds='0-19', comparator_parts='parts_b')
    if t == 'b_contrasts.csv':            # aggregate_b.py:91, 107-109: main label, all training rows, three regimes
        assert lab == 'insurance' and cell.startswith('regime='), row['cell_key']
        reg = cell.split('=', 1)[1]
        u['unit_q'] = {'q 4-256 pooled': '4;8;12;64;128;256', 'q 64-256': '64;128;256'}[reg]
        sel, col, by = dict(regime=reg, a=a, b=b, metric=m, model=enc), 'mean_delta', 'aggregate_b.py'
    elif t == 'c2_contrasts.csv':         # aggregate_b.py:140-155: main label, training subsample draw 0, by number of training rows
        assert lab == 'insurance' and cell.startswith('ntrain='), row['cell_key']
        n = cell.split('=', 1)[1]
        u.update(unit_ntag=n, unit_q='4;8')
        sel, col, by = dict(ntrain=n, a=a, b=b, metric=m, model=enc), 'mean_delta', 'aggregate_b.py'
    elif t == 'c3_contrasts.csv':         # aggregate_b.py:160-171: finding labels, q 4, 8, 12
        assert cell == 'label=' + lab, row['cell_key']
        u['unit_q'] = '4;8;12'
        sel, col, by = dict(label=lab, a=a, b=b, metric=m, model=enc), 'mean_delta', 'aggregate_b.py'
    elif t == 'b02_contrasts.csv':        # aggregate_b02.py: finding labels, q 64, 128, 256, AUC only
        assert cell == 'q64-256' and m == 'auc', row['cell_key']
        u.update(arm_parts='parts_b02', comparator_parts='parts_b02', unit_q='64;128;256')
        sel, col, by = dict(regime='q64-256', label=lab, model=enc, a=a, b=b), 'mean', 'aggregate_b02.py'
    elif t in ('b01_cells.csv', 'b01b_cells.csv'):      # aggregate_b01.py, aggregate_b01b.py: Fashion-MNIST coat against pullover, q 64, unplanted, 100 seeds
        assert lab == 'fashion-mnist' and cell == 'q64' and m == 'auc', row['cell_key']
        u.update(arm_parts='parts_b01', unit_model='fmnist_coat_pullover', unit_label='public', unit_q='64', unit_seeds='0-99')
        if t == 'b01_cells.csv':
            u['comparator_parts'] = 'parts_b01'
            sel, by = dict(model='fmnist_coat_pullover', q='64', planted='none', a=a, b=b), 'aggregate_b01.py'
        else:
            assert b.startswith('C12_'), row['cell_key']
            u['comparator_parts'] = 'parts_b01b_c12'
            sel, by = dict(a=a, b=b), 'aggregate_b01b.py'
        col = 'mean'
    elif t == 'c12_contrasts.csv':        # aggregate_c12.py: HB from parts_b, C12 from parts_c12
        assert b.startswith('C12_') and m == 'auc', row['cell_key']
        u['comparator_parts'] = 'parts_c12'
        if cell.startswith('ntrain='):
            n = cell.split('=', 1)[1]
            assert lab == 'insurance'
            u.update(unit_ntag=n, unit_q='4;8')
            sel = dict(group='C2', subset=n, a=a, b=b, metric=m, model=enc)
        else:
            assert cell == 'label=' + lab, row['cell_key']
            u['unit_q'] = '4;8;12'
            sel = dict(group='C3', subset=lab, a=a, b=b, metric=m, model=enc)
        col, by = 'mean_delta', 'aggregate_c12.py'
    elif t == 'h2_contrasts.csv':         # aggregate_h2.py: HB, H7 and C7 from parts_b, C7m from parts_c7m
        assert cell == 'label=' + lab and m == 'auc', row['cell_key']
        u['unit_q'] = '4;8;12'
        u['comparator_parts'] = 'parts_c7m' if b.startswith('C7m_') else 'parts_b'
        sel, col, by = dict(group='C3', subset=lab, a=a, b=b, metric=m, model=enc), 'mean_delta', 'aggregate_h2.py'
    else:
        raise SystemExit('no rule for the source table ' + sf)
    lo, hi = (int(x) for x in u['unit_seeds'].split('-'))
    u['units_expected'] = (hi - lo + 1) * len(u['unit_q'].split(';'))
    u['fit_set'] = '|'.join([u['arm_parts'], u['unit_model'], u['unit_label'], 'n' + u['unit_ntag'], 'd' + u['unit_draw'], a])
    u['stored_table'] = sf
    u['stored_table_row'] = ';'.join('%s=%s' % kv for kv in sel.items())
    u['stored_value_column'] = col
    u['aggregated_by'] = by
    return u


def main():
    status = rd(os.path.join(CENSUS, 'lca_lead_status.csv'))
    cand = {r['cell_key'] for r in rd(os.path.join(CENSUS, 'lca_lead_candidates.csv'))}
    tg = [r for r in status if r['selection_flag'] == FLAG]
    keys = [r['cell_key'] for r in tg]
    assert len(set(keys)) == len(keys), 'cell_key is not unique among the targets'
    out = []
    for r in tg:
        assert r['selection_rule_kind'] in ('selects one kernel', 'weights the kernels'), r['cell_key']
        assert int(r['seeds']) == int(r['seeds_main']), r['cell_key']
        u = fits_of(r)
        lo, hi = (int(x) for x in u['unit_seeds'].split('-'))
        assert hi - lo + 1 == int(r['seeds']), (r['cell_key'], r['seeds'])
        out.append(dict(cell_key=r['cell_key'], candidate_cell='yes' if r['cell_key'] in cand else 'no', label_class=r['label_class'], source_file=r['source_file'],
                        quantum_arm=r['quantum_arm'], comparator=r['comparator'], encoder=r['encoder'], data_or_label=r['data_or_label'], cell=r['cell'], metric=r['metric'],
                        selection_rule_kind=r['selection_rule_kind'], census_seeds=r['seeds'], census_lead_main=r['lead_main'], **u))
    with open(os.path.join(HERE, 'targets.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=COLS, lineterminator='\n')
        w.writeheader()
        w.writerows(out)
    sets = sorted({r['fit_set'] for r in out})
    units = set()
    for r in out:
        lo, hi = (int(x) for x in r['unit_seeds'].split('-'))
        for q in r['unit_q'].split(';'):
            for s in range(lo, hi + 1):
                units.add((r['fit_set'], q, s))
    print('lead cells in the census table: %d; targets (flag "%s"): %d; of the %d candidate cells: %d are targets' % (len(status), FLAG, len(out), len(cand), sum(r['candidate_cell'] == 'yes' for r in out)))
    print('by rule kind:', {k: sum(r['selection_rule_kind'] == k for r in out) for k in ('selects one kernel', 'weights the kernels')})
    print('by arm:', {k: sum(r['quantum_arm'] == k for r in out) for k in sorted({r['quantum_arm'] for r in out})})
    print('distinct fit sets: %d; distinct fits of an arm (units): %d; fits summed over the cells: %d' % (len(sets), len(units), sum(r['units_expected'] for r in out)))
    for s in sets:
        print('  ', s)
    return 0


if __name__ == '__main__':
    sys.exit(main())
