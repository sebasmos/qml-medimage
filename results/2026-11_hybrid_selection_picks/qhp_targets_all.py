#!/usr/bin/env python3
"""qhp_targets_all.py: every row of the census whose selection status is "pick or weight not stored", with the fits it pools
(RUNBOOK.md, amendment 2, point 1).

Reads results/2026-11_lead_census_all_runs/lca_advantages_cells.csv.gz (the extended census table) and
lca_selection_sources.json (the census's own map from source table, protocol and cell to a fit set), and writes
targets_all.csv next to this script: one row per flagged census row, identified by its position in the census table
(census_row, data rows counted from 0), with the part folder, file filter and q cells of the fits of its arm, or the
reason why no stored file can resolve it. Every flagged row must match exactly one entry of the census map.

Standard library only. Reads no result of the arms.
  python3 qhp_targets_all.py
"""
import csv
import gzip
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
CENSUS = os.path.join(RES, '2026-11_lead_census_all_runs')
HK = '2026-11_method_hybrid_kernels_pqk'
FLAG = 'pick or weight not stored'
NO_COLUMN = 'not resolvable: no column for the pick or the weights'
ENCODERS = ['medsiglip-448-v2', 'rad-dino']
ALLQ = [4, 8, 12, 64, 128, 256]
COLS = ['census_row', 'cell_key', 'means_only', 'source_file', 'reader', 'experiment', 'protocol', 'data_or_label', 'encoder', 'cell', 'quantum_arm', 'comparator', 'metric', 'census_n_seeds',
        'census_delta', 'census_rule_kind', 'census_fit_set', 'plan', 'arm_method', 'groups', 'comparator_parts', 'comparator_method', 'check2']
B01 = {'DYRK1A activity (ChEMBL)': ('dyrk1a', 'none'), 'DYRK1A descriptors, labels planted from the projected kernel': ('dyrk1a', 'pqk'),
       'fashion-mnist': ('fmnist_coat_pullover', 'none'), 'fashion-mnist pixels, labels planted from the projected kernel': ('fmnist_coat_pullover', 'pqk')}
REGIME = {'regime=q 4-12': [4, 8, 12], 'regime=q 64-256': [64, 128, 256], 'regime=q 4-256 pooled': ALLQ, 'small(4,8,12)': [4, 8, 12], 'mean over q 4, 8, 12': [4, 8, 12],
          'mean over q 64, 128, 256': [64, 128, 256], 'mean over q 8 and 12': [8, 12], 'q64-256': [64, 128, 256], 'mean over q 4 to 256 and both encoders': ALLQ}


def qs_of(cell):
    if cell in REGIME:
        return REGIME[cell]
    m = re.fullmatch(r'q(\d+)', cell)
    if not m:
        raise SystemExit('cell not understood: ' + cell)
    return [int(m.group(1))]


def group(parts, model, label, qs, ptag='none', ntag='0', template='std'):
    return '|'.join([parts, template, model, label, ptag, str(ntag), '0', ','.join(str(q) for q in qs)])


def flip_tag(planted, flip):
    """The planted tag of a file name (run_b.py, function compute): no suffix at the default flip of 0.10."""
    return planted if abs(flip - 0.10) < 1e-9 else '%s-f%d' % (planted, int(round(100 * flip)))


L56 = None


def l56_variant(r):
    """l56_cells.csv holds both variants (pls, lda) of the first run in its rows "gap <variant>: arm minus comparator"; the census row is found by its value."""
    global L56
    if L56 is None:
        with open(os.path.join(RES, HK, 'l56_cells.csv'), newline='') as f:
            L56 = list(csv.DictReader(f))
    hit = {x['variant'] for x in L56 if x['model'] == r['encoder'] and x['cell'] == r['cell'] and x['contrast'] == 'gap %s: %s minus %s' % (x['variant'], r['quantum_arm'], r['comparator'])
           and abs(float(x['mean']) - float(r['delta_quantum_minus_comparator'])) < 1e-12}
    if len(hit) != 1:
        raise SystemExit('l56 row not found by its value: ' + r['cell_key'])
    return hit.pop()


def plan(r):
    """(plan, arm_method, groups, comparator_parts, comparator_method, check2) of one flagged census row.
    comparator_parts: empty if the comparator is a row of the arm's own part files, else the folder that holds it; check2: 'generic' or the reason why check 2 cannot be run."""
    folder, t = r['source_file'].split('/', 1)
    P = '' if r['protocol'] in ('', 'nan') else r['protocol']
    C, L, E, A = r['cell'], r['data_or_label'], r['encoder'], r['quantum_arm']
    if folder != HK:
        # stacking run: the logistic stack writes no coefficients; Q2SAR follow-up: parts_fd holds metrics only (both looked at, amendment 2)
        assert (folder, t) in (('2026-11_method_stacking_diversity', 'comparison.csv'), ('2026-11_method_q2sar_replication', 'fd_summary.csv')), r['source_file']
        return NO_COLUMN, A, '', '', '', ''
    cmp_parts, cmp_method, check2 = '', r['comparator'], 'generic'
    if r['comparator'].startswith('C12_') or t == 'c12_contrasts.csv':      # aggregate_c12.py:68: C12 and the recomputed C7t both come from parts_c12
        cmp_parts = 'parts_b01b_c12' if t == 'b01b_cells.csv' else 'parts_c12'
    elif r['comparator'].startswith('C7m_'):
        cmp_parts = 'parts_b01b_c7m' if t == 'b01b_cells.csv' else 'parts_c7m'
    if t == 'l55_cells.csv':                                                 # aggregate_r4.py:154-162: the mkl sets are the alignf rows of parts_l55, rbf_cv is the stored one of parts_b
        if r['comparator'].endswith('_mkl'):
            cmp_method = r['comparator'][:-4] + '_alignf'
        elif r['comparator'] == 'rbf_cv':
            cmp_parts = 'parts_b'
    if t == 's18_cells.csv':
        check2 = 'none: subgroup AUC over part of the test rows, computed from the private scores store (aggregate_r4.py:590-609)'
    if t in ('b_contrasts.csv', 'b_means.csv'):
        assert L == 'insurance'
        g = [group('parts_b', E, 'insurance', qs_of(C))]
    elif t == 'c1_contrasts.csv':
        m = re.fullmatch(r'planted=(\w+) flip=([\d.]+)', C)
        g = [group('parts_b', E, 'insurance', [4, 8, 12], ptag=flip_tag(m.group(1), float(m.group(2))))]
    elif t in ('c2_contrasts.csv', 'c3_contrasts.csv', 'c12_contrasts.csv', 'h2_contrasts.csv'):
        if C.startswith('ntrain='):
            assert L == 'insurance'
            g = [group('parts_b', E, 'insurance', [4, 8], ntag=C[7:])]
        elif C.startswith('label='):
            assert C[6:] == L
            g = [group('parts_b', E, L, [4, 8, 12])]
        else:
            assert L == 'insurance' and C.startswith('regime=')
            g = [group('parts_b', E, 'insurance', qs_of(C))]
    elif t == 'b02_contrasts.csv':
        g = [group('parts_b02', E, L, qs_of(C))]
    elif t in ('b01_cells.csv', 'b01b_cells.csv'):
        model, planted = B01[L]
        g = [group('parts_b01', model, 'public', qs_of(C), ptag=planted)]
    elif t == 'neg_contrasts.csv':
        g = [group('parts_neg', E, 'insurance', qs_of(C), ptag='shuffle-f0')]
    elif t == 'neg_methods.csv':
        assert E == 'both encoders pooled'
        g = [group('parts_neg', e, 'insurance', qs_of(C), ptag='shuffle-f0') for e in ENCODERS]
    elif t == 'p1_contrasts.csv':
        m = re.fullmatch(r'planted=(\w+) flip=([\d.]+), mean over q 64, 128, 256', C)
        g = [group('parts_p1', E, 'insurance', [64, 128, 256], ptag=flip_tag(m.group(1), float(m.group(2))))]
    elif t == 'x03_cells.csv':
        g = [group('parts_x03', E, 'insurance', qs_of(C))]
    elif t == 'm22b_cells.csv':
        g = [group('parts_m22b' if P.startswith('M22b full rerun') else 'parts_b', E, 'insurance', qs_of(C))]
        assert P.startswith(('M22b full rerun', 'follow-up B stored fits')), P
    elif t == 'd20_cells.csv':
        g = [group({'D20 tie-break first': 'parts_d20_first', 'D20 tie-break last': 'parts_d20_last'}[P], E, 'insurance', qs_of(C))]
    elif t in ('d20b_noise.csv', 's18_cells.csv'):
        g = [group('parts_scores', E, 'insurance', qs_of(C))]
    elif t == 'c13_intervals.csv':
        g = [group('parts_scores' if P.startswith('C13 scores-store rerun') else 'parts_b', E, 'insurance', qs_of(C))]
        assert P.startswith(('C13 scores-store rerun', 'C13 table, stored parts_b fits')), P
    elif t == 'b33_contrasts.csv':
        g = [group('parts_b33', E, 'insurance', qs_of(C))]
    elif t == 'l1_contrasts.csv':
        g = [group('parts_fixleak', E, 'insurance', qs_of(C))]
    elif t == 'k09_cells.csv':
        g = [group('parts_k09', E, 'insurance', qs_of(C))]
    elif t == 'l55_cells.csv':
        g = [group('parts_l55', E, 'insurance', qs_of(C))]
        A = {'HB_mkl': 'HB_alignf', 'H7_mkl': 'H7_alignf'}[A]         # aggregate_r4.py:154-162: the mkl arms are these rows of parts_l55
    elif t == 'l56_cells.csv':
        g = [group('parts_l56_' + l56_variant(r), E, 'insurance', qs_of(C))]
    elif t in ('l56b_cells.csv', 'l56c_cells.csv'):
        arm = P.split('arm ', 1)[1]
        arm = {'fair': 'fair', 'nan': 'null', 'null': 'null', 'pca': 'pca', 'rand': 'rand', 'pls': 'fair'}[arm]      # "nan" is the arm "null" read by pandas; arm pls of L56c is the fair arm of L56b
        g = [group('parts_l56b_' + arm if arm in ('fair', 'null') else 'parts_l56c_' + arm, E, 'insurance', qs_of(C), ptag=arm, template='arm')]
    else:
        raise SystemExit('no rule for the source table ' + r['source_file'])
    return 'part files', A, ' ;; '.join(g), cmp_parts, cmp_method, check2


def main():
    smap = json.load(open(os.path.join(CENSUS, 'lca_selection_sources.json')))
    entries = next(v for v in smap.values() if isinstance(v, list) and v and isinstance(v[0], dict) and 'fit_set' in v[0]) if isinstance(smap, dict) else smap
    out, by_file = [], {}
    with gzip.open(os.path.join(CENSUS, 'lca_advantages_cells.csv.gz'), 'rt', newline='') as f:
        for i, r in enumerate(csv.DictReader(f)):
            if r['selection_status'] != FLAG:
                continue
            P = '' if r['protocol'] in ('', 'nan') else r['protocol']
            hit = [e for e in entries if e['source_file'] == r['source_file'] and P.startswith(e['protocol_starts_with']) and r['cell'].startswith(e.get('cell_starts_with', ''))]
            if len(hit) != 1:
                raise SystemExit('%d entries of the census map match row %d (%s)' % (len(hit), i, r['cell_key']))
            pl, method, groups, cmp_parts, cmp_method, check2 = plan(r)
            for g in groups.split(' ;; ') if groups else []:
                parts = g.split('|')[0]
                if not re.search(r'\b' + re.escape(parts) + r'\b', hit[0]['fit_set']):
                    raise SystemExit('row %d: folder %s is not in the fit set of the census map (%s)' % (i, parts, hit[0]['fit_set']))
            out.append(dict(census_row=i, cell_key=r['cell_key'], means_only=r['means_only'], source_file=r['source_file'], reader=r['reader'], experiment=r['experiment'], protocol=P,
                            data_or_label=r['data_or_label'], encoder=r['encoder'], cell=r['cell'], quantum_arm=r['quantum_arm'], comparator=r['comparator'], metric=r['metric'],
                            census_n_seeds=r['n_seeds'], census_delta=r['delta_quantum_minus_comparator'], census_rule_kind=r['selection_rule_kind'], census_fit_set=hit[0]['fit_set'], plan=pl,
                            arm_method=method, groups=groups, comparator_parts=cmp_parts, comparator_method=cmp_method, check2=check2))
            k = by_file.setdefault(r['source_file'], [0, 0, 0])
            k[0] += 1
            k[1] += r['means_only'] in ('1', 'True', '1.0')
            k[2] += pl != 'part files'
    with open(os.path.join(HERE, 'targets_all.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=COLS, lineterminator='\n')
        w.writeheader()
        w.writerows(out)
    print('flagged rows: %d (paired %d, means only %d); distinct cell_key: %d; source tables: %d; arms: %d; rows with no column to read: %d'
          % (len(out), sum(r['means_only'] not in ('1', 'True', '1.0') for r in out), sum(r['means_only'] in ('1', 'True', '1.0') for r in out), len({r['cell_key'] for r in out}), len(by_file),
             len({r['quantum_arm'] for r in out}), sum(r['plan'] != 'part files' for r in out)))
    for sf in sorted(by_file):
        print('  %-62s rows %4d  means only %4d  no column %3d' % (sf, *by_file[sf]))
    folders = sorted({g.split('|')[0] for r in out for g in r['groups'].split(' ;; ') if g})
    print('part folders:', ', '.join(folders))
    return 0


if __name__ == '__main__':
    sys.exit(main())
