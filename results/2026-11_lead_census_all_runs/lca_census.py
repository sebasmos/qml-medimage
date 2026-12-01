#!/usr/bin/env python
"""lca_census.py: the stored census logic (results/2026-11_lead_census/lead_census.py) applied to the extended table of
this folder (RUNBOOK.md: sections 4, 7, 8 and amendments 1 to 5).

  python -B results/2026-11_lead_census_all_runs/lca_census.py

Reads lca_advantages_cells.csv.gz (md5 of the compressed file and of its content pinned below), lca_not_counted.csv,
lca_sources.csv, lca_readers_stage2.json, lca_readers_stage2b.json, lca_pair_facts.json and lca_folder_classes.json of this folder, and tracked files of
results/2026-11_lead_census for the check of the stored counts. Nothing is refitted.

The stored script is imported, not copied: with_holm(), count(), weighted(), its constants and its subset definitions
are used as they are; the flag statements of its main() are repeated in flags() for the stored rows, and the new rows
carry the flags their readers declare (amendment 3, point 7).

Count 1 (every reading) is the main count: its files have the names and columns of the stored census. Count 2 (each
cell once: stored rows and first readings, Holm inside what remains of each family) is written to distinct_cells/.

Amendment 5: the complete version counts with the exact relation for a complemented one-sided p (column
p_two_sided_exact); the stored version is reproduced with the stored expression before that column is taken.
"""
import contextlib
import csv
import gzip
import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import sys

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
SRC = os.path.join(HERE, 'lca_advantages_cells.csv.gz')
SRC_GZ_MD5 = 'e2434fb8b2b053950ef237d88194c38d'                                   # md5 of lca_advantages_cells.csv.gz, as listed in checksums.md5
SRC_TEXT_MD5 = 'dad4bc37584c52bc83e2a8b55ffc0520'                               # md5 of its content (the same on every zlib)
STORED_DIR = os.path.join(RES, '2026-11_lead_census')
V_STORED = '2026-11-11'
ALPHA = 0.05
D2 = os.path.join(HERE, 'distinct_cells')

spec = importlib.util.spec_from_file_location('lead_census_stored', os.path.join(STORED_DIR, 'lead_census.py'))
LC = importlib.util.module_from_spec(spec)
spec.loader.exec_module(LC)
FAM, STRONG = LC.FAM, LC.STRONG
assert LC.ALPHA == ALPHA
VERSION_NAMES = ['V1 all stored contrasts', 'V2 without the mis-scaled kernel arms and the mixed-weight contrasts',
                 'V3 additionally without the experiments on the earlier embedding files',
                 'V3r sensitivity: V2 without only the rows on the mixed MedSigLIP files']
CLASS_ORDER = ['untuned, unweighted', 'untuned', 'tuned or matched classical', 'best tuned classical set']
SEL_MIXED, SEL_ALL = 'classical member in some fits', 'quantum member in every fit'
# amendment 9: flags after the picks folder was read, and the status of pools without a classical member
SEL_NOW, SEL_NOT_W, SEL_NOT_P, SEL_QONLY = ('no quantum member with a stored weight in some fits', 'weight on the quantum member not stored', 'pick not stored',
                                            'selection among quantum kernels only')
SEL_NOT = [SEL_NOT_W, SEL_NOT_P]
SEL_FLAGGED = [SEL_MIXED, SEL_NOW] + SEL_NOT


def selection_flag(status, classical_or_without, fits):
    if status in ('', SEL_ALL, SEL_QONLY):
        return ''
    if status == SEL_MIXED:
        return f'selection picked a classical member in {int(classical_or_without)} of {int(fits)} fits'
    if status == SEL_NOW:
        return f'no quantum member with a stored weight in {int(classical_or_without)} of {int(fits)} fits'
    assert status in SEL_NOT, status
    return status
S_MEANS, S_MEANS2 = 'pairings stored as means only, every pairing', 'pairings stored as means only, on cells that no paired row reads'
S_STORED, S_ALL, S_FIRST, S_NEW, S_NEWFIRST = ('stored rows (11 Nov 2026)', 'count 1: stored rows and every new row',
                                               'count 2: stored rows and first readings of new cells', 'new rows alone, every reading',
                                               'new rows alone, first readings')
STORED_COLS = ['source_file', 'experiment', 'protocol', 'data_or_label', 'encoder', 'cell', 'quantum_arm', 'comparator', 'comparator_class',
               'metric', 'n_seeds', 'delta_quantum_minus_comparator', 'p_two_sided', 'p_kind', 'interval_lo', 'interval_hi',
               'holm_stored_in_source', 'note', 'family_size', 'p_holm_family', 'nominally_ahead', 'ahead_after_holm', 'behind_after_holm',
               'ahead_after_both_holm', 'interval_above_0', 'interval_below_0']
LIST_COLS = ['census_stage', 'commit_group', 'source_folder', 'source_file', 'experiment', 'protocol', 'data_or_label', 'label_kind', 'encoder', 'cell',
             'quantum_arm', 'comparator', 'comparator_class', 'kernel_kind', 'metric', 'n_seeds', 'delta_quantum_minus_comparator', 'p_two_sided',
             'family_size_v', 'p_holm_v', 'holm_stored_in_source', 'passes_stored_holm_or_none_stored', 'interval_lo', 'interval_hi', 'run_status',
             'runbook_before_run', 'reading_class', 'reading_kind', 'first_reading_source', 'mis_scaled_kernel', 'mixed_weight',
             'earlier_files_experiment', 'pooled_cell', 'label_class', 'means_only', 'not_plain_kernel_svm', 'product_circuit', 'cell_key']
REAL_NEW = ['real', 'benchmark']                            # new rows that the stored subset "real labels" would hold (it held the public data sets too)


def md5_file(path):
    return hashlib.md5(open(path, 'rb').read()).hexdigest()


def flags(d):
    """Stored rows: the flag statements of the stored main(), with the stored constants. New rows: what their readers declare."""
    d = d.copy()
    new = (d.census_version != V_STORED).to_numpy()
    named = d.source_file.isin(LC.WEIGHT_NAMED)
    stored_flags = {
        'mis_scaled_kernel': d.quantum_arm.isin(LC.MIS_SCALED).astype(int),
        'mixed_weight': (named & (d.quantum_arm.map(LC.weighted) != d.comparator.map(LC.weighted))).astype(int),
        'earlier_files_experiment': d.source_file.str.startswith(LC.EARLIER).astype(int),
    }
    stored_flags['mixed_files_row'] = ((stored_flags['earlier_files_experiment'] == 1) & (d.encoder == LC.MIXED_ENCODER)).astype(int)
    for name, s in stored_flags.items():
        d[name] = np.where(new, d['new_' + name].fillna(0), s).astype(int)
    d['planted_signal'] = np.where(new, d.label_kind == 'planted', d.experiment.str.contains('planted-signal')).astype(int)
    d['kernel_kind'] = np.where(new, d.new_kernel_kind, np.where(d.quantum_arm.str.startswith(('HB_', 'H7_')), 'hybrid', 'pure quantum'))
    d['real_label'] = np.where(new, d.label_kind.isin(REAL_NEW), d.planted_signal == 0).astype(int)
    d['pooled'] = pooled_by_text(d)
    return d


def versions(d):
    """The four versions of the stored main(), Holm recomputed inside each family from the rows that remain."""
    keep2 = (d.mis_scaled_kernel == 0) & (d.mixed_weight == 0)
    parts = [d, d[keep2], d[keep2 & (d.earlier_files_experiment == 0)], d[keep2 & (d.mixed_files_row == 0)]]
    return {name: LC.with_holm(x) for name, x in zip(VERSION_NAMES, parts)}


def lead_columns(x):
    x = x.copy()
    ah = (x.delta_quantum_minus_comparator > 0) & (x.p_holm_v < ALPHA)
    bh = (x.delta_quantum_minus_comparator < 0) & (x.p_holm_v < ALPHA)
    x['ahead_h'], x['behind_h'] = ah.astype(int), bh.astype(int)
    x['passes_stored_holm_or_none_stored'] = (ah & (x.holm_stored_in_source.isna() | (x.holm_stored_in_source < ALPHA))).astype(int)
    return x


def census_files(d, out, check_whole_families):
    """The files of the stored census, same names and columns, for the rows of d (written to out)."""
    os.makedirs(out, exist_ok=True)
    V = versions(d)
    if check_whole_families:                               # whole families leave in V2 and V3: no adjusted p may move
        for k in VERSION_NAMES[:3]:
            assert np.allclose(V[k].p_holm_v.to_numpy(), V[k].p_holm_family.to_numpy(), equal_nan=True, rtol=0, atol=1e-12), k
    tot, cls, exp, head, full = [], [], [], [], []
    lines_full = [ln for ln in d.loc[(d.census_version != V_STORED) & (d.new_full_size_mimic == 1), 'line'].drop_duplicates()]
    for name, x in V.items():
        tot.append(dict(version=name, **LC.count(x)))
        for c in CLASS_ORDER:
            cls.append(dict(version=name, comparator_class=c, **LC.count(x[x.comparator_class == c])))
        for (e, c), g in x.groupby(['experiment', 'comparator_class'], sort=False):
            exp.append(dict(version=name, experiment=e, comparator_class=c, **LC.count(g)))
        strong = x.comparator_class.isin(STRONG)
        real = x[strong & (x.real_label == 1)]
        for kk in ['pure quantum', 'hybrid']:              # the five subsets of the stored census first, under their stored names
            head.append(dict(version=name, subset=f'real labels, tuned, matched or best classical comparator, {kk} kernel', **LC.count(real[real.kernel_kind == kk])))
        head.append(dict(version=name, subset='planted-signal controls, tuned or matched classical comparator', **LC.count(x[strong & (x.planted_signal == 1)])))
        mn = x[x.source_file.str.contains('mnist_fmnist')]
        head.append(dict(version=name, subset='MNIST and Fashion-MNIST, tuned comparator', **LC.count(mn[mn.comparator_class.isin(STRONG)])))
        head.append(dict(version=name, subset='MNIST and Fashion-MNIST, untuned comparator', **LC.count(mn[~mn.comparator_class.isin(STRONG)])))
        # further subsets of the complete version
        weak = x[~strong & (x.real_label == 1)]
        head.append(dict(version=name, subset='real labels, untuned comparator', **LC.count(weak)))
        head.append(dict(version=name, subset='real labels, untuned comparator without class weights', **LC.count(weak[weak.comparator_class == 'untuned, unweighted'])))
        head.append(dict(version=name, subset='real labels, tuned or matched classical comparator', **LC.count(x[(x.comparator_class == STRONG[0]) & (x.real_label == 1)])))
        head.append(dict(version=name, subset='real labels, best of a tuned classical set', **LC.count(x[(x.comparator_class == STRONG[1]) & (x.real_label == 1)])))
        head.append(dict(version=name, subset='planted-signal controls, untuned comparator', **LC.count(x[~strong & (x.planted_signal == 1)])))
        for kind, label in [('engineered', 'engineered labels'), ('permuted', 'permuted labels (null controls)'), ('synthetic', 'synthetic data')]:
            sel = x[x.label_kind == kind]
            head.append(dict(version=name, subset=f'{label}, tuned, matched or best classical comparator', **LC.count(sel[sel.comparator_class.isin(STRONG)])))
            head.append(dict(version=name, subset=f'{label}, untuned comparator', **LC.count(sel[~sel.comparator_class.isin(STRONG)])))
        for lc in LABEL_CLASSES:                           # amendment 5, point 5: every label class apart
            sel = x[x.label_class == lc]
            for kk in ['pure quantum', 'hybrid']:
                head.append(dict(version=name, subset=f'label class {lc}: tuned, matched or best classical comparator, {kk} kernel',
                                 **LC.count(sel[sel.comparator_class.isin(STRONG) & (sel.kernel_kind == kk)])))
            head.append(dict(version=name, subset=f'label class {lc}: untuned comparator', **LC.count(sel[~sel.comparator_class.isin(STRONG)])))
        clinical = x[(x.census_version != V_STORED) & (x.label_kind == 'real')]
        head.append(dict(version=name, subset='new rows on clinical or administrative labels, tuned, matched or best classical comparator, pure quantum kernel',
                         **LC.count(clinical[clinical.comparator_class.isin(STRONG) & (clinical.kernel_kind == 'pure quantum')])))
        allm = np.zeros(len(x), bool)
        for label, f in LC.FULL_SIZE_MIMIC.items():        # the five stored experiments, as the stored census defines them (its rows only)
            m = f(x).to_numpy() & (x.census_version == V_STORED).to_numpy()
            allm |= m
            full.append(dict(version=name, experiment=label, **LC.count(x[m])))
        full.append(dict(version=name, experiment='all five', **LC.count(x[allm])))
        newfull = ((x.census_version != V_STORED) & (x.new_full_size_mimic == 1) & x.comparator_class.isin(STRONG) & (x.kernel_kind == 'pure quantum')
                   & (x.label_kind == 'real')).to_numpy()
        for ln in lines_full:
            full.append(dict(version=name, experiment='added: ' + ln, **LC.count(x[newfull & (x.line == ln).to_numpy()])))
        full.append(dict(version=name, experiment='all full-size experiments of the complete version', **LC.count(x[allm | newfull])))
    TOT, CLS, EXP, HEAD, FULL = (pd.DataFrame(t) for t in (tot, cls, exp, head, full))
    TOT.to_csv(os.path.join(out, 'census_versions.csv'), index=False)
    CLS.to_csv(os.path.join(out, 'census_by_comparator_class.csv'), index=False)
    EXP.to_csv(os.path.join(out, 'census_by_experiment.csv'), index=False)
    HEAD.to_csv(os.path.join(out, 'census_subsets.csv'), index=False)
    FULL.to_csv(os.path.join(out, 'census_full_size_mimic.csv'), index=False)
    v1 = V[VERSION_NAMES[0]]
    rem = []
    groups = [('mis-scaled kernel arm', v1.mis_scaled_kernel == 1), ('mixed-weight contrast', v1.mixed_weight == 1),
              ('both mis-scaled and mixed-weight', (v1.mis_scaled_kernel == 1) & (v1.mixed_weight == 1)),
              ('removed in V2 (either)', (v1.mis_scaled_kernel == 1) | (v1.mixed_weight == 1)),
              ('experiments on the earlier embedding files', v1.earlier_files_experiment == 1),
              ('of these, rows on the mixed MedSigLIP files', v1.mixed_files_row == 1)]
    for label, m in groups:
        rem.append(dict(exclusion=label, source_file='all', quantum_arm='all', comparator='all', **LC.count(v1[m])))
    for label, m in [groups[3], groups[4]]:
        for (s, qa, cb), g in v1[m].groupby(['source_file', 'quantum_arm', 'comparator'], sort=False):
            rem.append(dict(exclusion=label, source_file=s, quantum_arm=qa, comparator=cb, **LC.count(g)))
    pd.DataFrame(rem).to_csv(os.path.join(out, 'census_removed.csv'), index=False)
    fl = ['mis_scaled_kernel', 'mixed_weight', 'earlier_files_experiment', 'planted_signal', 'kernel_kind']
    L1 = lead_columns(v1)
    fam = L1.groupby(FAM + ['experiment', 'comparator_class'] + fl, sort=False).agg(
        cells=('cell', 'size'), cells_on_mixed_files=('mixed_files_row', 'sum'), ahead_on_mean=('delta_quantum_minus_comparator', lambda s: int((s > 0).sum())),
        ahead_after_holm=('ahead_h', 'sum'), behind_after_holm=('behind_h', 'sum')).reset_index()
    for name in V:
        keys = set(map(tuple, V[name][FAM + fl].drop_duplicates().itertuples(index=False)))
        fam['in_' + name.split(' ')[0]] = [int(tuple(r) in keys) for r in fam[FAM + fl].itertuples(index=False)]
    fam.to_csv(os.path.join(out, 'census_families_flags.csv'), index=False)
    return TOT, CLS, HEAD, FULL, L1


def by_cell(L):
    """Rows ahead after Holm, one line per cell."""
    a = L[L.ahead_h == 1]
    if not len(a):
        return pd.DataFrame()
    g = a.groupby('cell_key', sort=False)
    out = g.agg(
        label_kind=('label_kind', 'first'), comparator_class=('comparator_class', lambda s: '; '.join(sorted(set(s)))), kernel_kind=('kernel_kind', 'first'),
        line=('line', 'first'), data_or_label=('data_or_label', 'first'), encoder=('encoder', 'first'), cell=('cell', 'first'), metric=('metric', 'first'),
        quantum_arms=('quantum_arm', lambda s: '; '.join(sorted(set(s)))), comparators=('comparator', lambda s: '; '.join(sorted(set(s)))),
        rows_ahead_after_holm=('cell', 'size'), of_these_pass_stored_holm=('passes_stored_holm_or_none_stored', 'sum'),
        stored_rows=('census_stage', lambda s: int((s == 'stored').sum())), first_readings=('reading_class', lambda s: int((s == 'first reading').sum())),
        repeat_readings=('reading_class', lambda s: int((s == 'repeat reading').sum())), seeds=('n_seeds', lambda s: ', '.join(str(int(v)) for v in sorted(set(s.dropna())))),
        smallest_difference=('delta_quantum_minus_comparator', 'min'), largest_difference=('delta_quantum_minus_comparator', 'max'),
        largest_holm_p=('p_holm_v', 'max'), run_status=('run_status', lambda s: '; '.join(sorted(set(s)))), commit_groups=('commit_group', lambda s: ''.join(sorted(set(s)))),
        mis_scaled=('mis_scaled_kernel', 'max'), mixed_weight=('mixed_weight', 'max'), pooled_cell=('pooled_cell', 'max'),
        real_label=('real_label', 'max'), planted_signal=('planted_signal', 'max'), label_class=('label_class', 'first'),
        not_plain_kernel_svm=('not_plain_kernel_svm', 'max'), product_circuit=('product_circuit', 'max'),
        source_folders=('source_folder', lambda s: '; '.join(sorted(set(v.replace('2026-11_', '') for v in s))))).reset_index()
    readings = L.groupby('cell_key').agg(readings_in_table=('cell', 'size'), readings_behind_after_holm=('behind_h', 'sum'))
    return out.join(readings, on='cell_key')


INDEPENDENT_KINDS = ['stored row', 'first seed set of the run', 'other seeds or splits']
POOLED_SEEDS = 'pooled seeds (overlaps a reading already counted)'
LABEL_CLASSES = ['real', 'public', 'engineered', 'planted', 'permuted', 'synthetic']
MC_DRAWS = {'2026-11_method_hybrid_kernels_pqk/b01b_cells.csv': 200000}
STATUS_ORDER = ['single reading', 'reversed', 'confirmed by a second reading', 'lead in a pooled reading only', 'ahead again on the same data', 'not repeated']


def cell_count(x):
    """Rows and distinct cells ahead and behind after Holm, with the size of the leads."""
    c = LC.count(x)
    dq = x.delta_quantum_minus_comparator
    ah, bh = (dq > 0) & (x.p_holm_v < ALPHA), (dq < 0) & (x.p_holm_v < ALPHA)
    lead = x[ah]
    fa = lead[lead.metric.astype(str).str.lower().str.contains('f1|auc')]
    top = lead.loc[lead.delta_quantum_minus_comparator.idxmax()] if len(lead) else None
    return dict(contrasts=c['contrasts'], contrasts_with_p=c['contrasts_with_p'], families=c['families'], cells=x.cell_key.nunique(),
                ahead_on_mean=c['ahead_on_mean'], behind_on_mean=c['behind_on_mean'],
                ahead_after_holm=c['ahead_after_holm'], cells_ahead_after_holm=x.cell_key[ah].nunique(),
                behind_after_holm=c['behind_after_holm'], cells_behind_after_holm=x.cell_key[bh].nunique(),
                ahead_after_holm_of_a_mis_scaled_arm=int((ah & (x.mis_scaled_kernel == 1)).sum()),
                ahead_after_holm_of_a_mixed_weight_contrast=int((ah & (x.mixed_weight == 1)).sum()),
                ahead_after_holm_means_pooled_cells=int((ah & (x.pooled == 1)).sum()),
                smallest_lead=float(lead.delta_quantum_minus_comparator.min()) if len(lead) else '',
                largest_lead=float(top.delta_quantum_minus_comparator) if len(lead) else '', largest_lead_metric=top.metric if len(lead) else '',
                largest_lead_in_f1_or_auc=float(fa.delta_quantum_minus_comparator.max()) if len(fa) else '')


def paragraph(x, scope, version):
    """Every number of the stored paragraph, by comparator group, label class and kind of kernel."""
    rows = []
    strong = x.comparator_class.isin(STRONG)
    groups = [('all comparators', pd.Series(True, index=x.index)), ('untuned comparators', ~strong), ('tuned or matched classical', x.comparator_class == STRONG[0]),
              ('best of a tuned classical set', x.comparator_class == STRONG[1]), ('tuned, matched or best', strong)]
    for gname, gm in groups:
        rows.append(dict(scope=scope, version=version, comparator_group=gname, label_class='all', kernel_kind='all', **cell_count(x[gm])))
        for lc in LABEL_CLASSES + ['stored definition of real labels: all but the planted-signal controls']:
            m = gm & ((x.label_class == lc) if lc in LABEL_CLASSES else (x.planted_signal == 0))
            rows.append(dict(scope=scope, version=version, comparator_group=gname, label_class=lc, kernel_kind='all', **cell_count(x[m])))
            for kk in ['pure quantum', 'hybrid']:
                rows.append(dict(scope=scope, version=version, comparator_group=gname, label_class=lc, kernel_kind=kk, **cell_count(x[m & (x.kernel_kind == kk)])))
    return rows


def pooled_by_text(x):
    """Fallback where no pair fact exists. New rows: the flag of the reader. Stored rows: single cell if the cell text holds exactly one qubit count."""
    cell = x.cell.astype(str)
    one_q = cell.str.count(r'(?<![A-Za-z])q ?=? ?\d+') == 1
    ranged = cell.str.contains(r'\d\s*(?:-|to|,)\s*\d') | cell.str.contains('pooled|mean over|regime=')
    return np.where(x.census_stage == 'stored', ~(one_q & ~ranged) | (x.encoder.astype(str) == 'ALL'), x.pooled_cell == 1).astype(int)


def regime_of(cell, pooled):
    cell = str(cell)
    if re.search(r'ntrain ?=? ?\d+|n_train ?=? ?\d+', cell):
        return 'small training set'
    if pooled:
        return 'pooled: ' + cell
    m = re.findall(r'(?<![A-Za-z])q ?=? ?(\d+)', cell)
    if len(m) == 1:
        q = int(m[0])
        return 'q up to 16' if q <= 16 else 'q 17 to 64' if q <= 64 else 'q above 64'
    return cell


# amendment 11: the replication readings of run 17 (each row tests one candidate cell, named by its key; the standing is that of the preregistered family)
QRP_FILE = '2026-11_candidate_leads_new_data/qrp_cells.csv'
QRP_MD5 = '57123f1183ed70cc7140de85906caf17'
QRP_FAMILY_FILE = '2026-11_candidate_leads_new_data/qrp_family_test.csv'
QRP_FAMILY_MD5 = '8187acb25fbd0ac92624afa9ce6bd962'


def qrp_suffix(key):
    """The parts of a cell key that a reading of run 17 shares with the cell it tests: label, encoder, cell, roles, metric (not the line, not the preprocessing arm)."""
    p = str(key).split('|')
    return '|'.join(p[1:4] + p[5:8])


def lead_status(L, facts):
    """One line per cell with a lead on a real or public label against a tuned, matched or best comparator (amendment 5, point 6)."""
    L = L.copy()
    L['key_no_comparator'] = L.cell_key_without_comparator
    strong = L.comparator_class.isin(STRONG)
    sel = (L.ahead_h == 1) & strong & L.label_class.isin(['real', 'public']) & (L.mis_scaled_kernel == 0) & (L.source_file != QRP_FILE)   # amendment 11, point 3
    fact = lambda r: facts.get((r.source_file, r.quantum_arm, r.comparator))
    by_key = {k: g for k, g in L[L.cell_key.isin(set(L.cell_key[sel]))].groupby('cell_key', sort=False)}
    by_nocomp = {k: g for k, g in L[strong & L.key_no_comparator.isin(set(L.key_no_comparator[sel]))].groupby('key_no_comparator', sort=False)}
    single = L[L.pooled == 0]
    out = []
    for key, a in L[sel].groupby('cell_key', sort=False):
        main = a.sort_values('p_holm_v', kind='stable').iloc[0]
        fs = [fact(r) for r in a.itertuples()]
        four = ['same_features', 'same_training_rows', 'same_preprocessing', 'same_class_weighting']
        no = [f for f in fs if f is not None and any(str(f.get(c, '')).lower() != 'yes' for c in four)]
        like = 'no' if no else 'not established' if any(f is None for f in fs) else 'yes'
        differs = '; '.join(dict.fromkeys(str(f.get('what_differs', '')) for f in no))
        fm = fact(main) or {}
        # the class weighting of the census flags against the pair facts
        wchk = []
        for r, f in zip(a.itertuples(), fs):
            established = (r.census_stage == 'stored' and r.source_file in LC.WEIGHT_NAMED) or (r.census_stage != 'stored' and r.new_weighting_established == 1)
            wchk.append('fact not established' if f is None else 'flag not established' if not established
                        else 'agree' if (str(f.get('same_class_weighting', '')).lower() == 'yes') == (r.mixed_weight == 0) else 'disagree')
        level_text = str(fm.get('cell_level', ''))
        pooled = 0 if level_text.lower().startswith('single cell') else 1 if level_text.lower().startswith('pooled') else int(main.pooled)
        mem = ''
        if pooled:
            m = ((single.source_folder == main.source_folder) & (single.data_or_label.astype(str) == str(main.data_or_label)) & (single.quantum_arm == main.quantum_arm)
                 & (single.comparator == main.comparator) & (single.metric.astype(str).str.lower() == str(main.metric).lower()))
            if str(main.encoder) not in ('ALL', '', 'nan'):
                m &= single.encoder.astype(str) == str(main.encoder)
            g = single[m]
            mem = f'{len(g)} rows: {int(g.ahead_h.sum())} ahead, {int(g.behind_h.sum())} behind after Holm, {int((g.delta_quantum_minus_comparator > 0).sum())} above 0 on the mean'
        rd = by_key[key]
        ahead_rows = rd[rd.ahead_h == 1]
        n_ind = int(ahead_rows.reading_kind.isin(INDEPENDENT_KINDS).sum())
        if len(rd) == 1:
            status = STATUS_ORDER[0]
        elif int(rd.behind_h.sum()) > 0:
            status = STATUS_ORDER[1]
        elif n_ind >= 2:
            status = STATUS_ORDER[2]
        elif (ahead_rows.reading_kind == POOLED_SEEDS).all():
            status = STATUS_ORDER[3]
        elif len(ahead_rows) >= 2:
            status = STATUS_ORDER[4]
        else:
            status = STATUS_ORDER[5]
        second = ''
        if status == STATUS_ORDER[2]:
            second = 'other seeds or splits' if (ahead_rows.reading_kind == 'other seeds or splits').any() else 'another run or file (seeds not established as different)'
        oth = by_nocomp[main.key_no_comparator].sort_values('delta_quantum_minus_comparator', kind='stable')
        worst = oth.iloc[0]
        best = oth[oth.comparator_class == STRONG[1]]
        step = 1.0 / (MC_DRAWS[main.source_file] + 1) if main.source_file in MC_DRAWS else 0.5 ** float(main.n_seeds)
        out.append(dict(
            main_row=main.name, cell_key=key, label_class=main.label_class, line=main.line, data_or_label=main.data_or_label, encoder=main.encoder, cell=main.cell, metric=main.metric,
            kernel_kind=main.kernel_kind, quantum_arm=main.quantum_arm, comparator=main.comparator, comparator_class=main.comparator_class,
            source_file=main.source_file, protocol=main.protocol, census_stage='; '.join(dict.fromkeys(a.census_stage)),
            not_plain_kernel_svm=int(a.not_plain_kernel_svm.max()),
            selection_status=main.selection_status, selection_rule_kind=main.selection_rule_kind, selection_fits=int(main.selection_fits),
            selection_fits_with_a_quantum_member=int(main.selection_fits_with_a_quantum_member), selection_picks=main.selection_picks,
            selection_flag=selection_flag(main.selection_status, main.selection_fits_classical_only, main.selection_fits),
            selection_read_from=main.selection_read_from,
            like_for_like=like, what_differs=differs, features_quantum=fm.get('features_quantum', ''), features_classical=fm.get('features_classical', ''),
            weighting_flag_check='; '.join(dict.fromkeys(wchk)),
            level='pooled' if pooled else 'single cell', level_from='pair facts' if level_text.lower().startswith(('single cell', 'pooled')) else 'cell text or reader flag',
            pooled_over=level_text if pooled else '', member_rows_in_table=mem, regime=regime_of(main.cell, pooled),
            in_V2=int(((a.mis_scaled_kernel == 0) & (a.mixed_weight == 0)).all()),
            in_V3=int(((a.mis_scaled_kernel == 0) & (a.mixed_weight == 0) & (a.earlier_files_experiment == 0)).all()),
            readme_status=fm.get('readme_status', 'not established'), readme_quote=fm.get('readme_quote', ''),
            readings=len(rd), seeds=', '.join(str(int(v)) for v in sorted(set(rd.n_seeds.dropna()))),
            reading_kinds='; '.join(f'{k}: {n}' for k, n in rd.reading_kind.value_counts(sort=False).items()),
            reading_files='; '.join(dict.fromkeys(rd.source_file)),
            readings_ahead_after_holm=int(rd.ahead_h.sum()), readings_behind_after_holm=int(rd.behind_h.sum()),
            readings_mean_above_zero=int((rd.delta_quantum_minus_comparator > 0).sum()), readings_mean_below_zero=int((rd.delta_quantum_minus_comparator < 0).sum()),
            readings_without_a_test=int(rd.p_two_sided.isna().sum()), independent_readings_ahead=n_ind, reading_status=status, second_reading_on=second,
            family_size=int(main.family_size_v), seeds_main=int(main.n_seeds), p_kind=main.p_kind,
            smallest_reachable_holm_p=min(1.0, float(main.family_size_v) * 2 * step), p_holm_main=float(main.p_holm_v),
            comparator_model=fm.get('comparator_model', ''), comparator_tuning=fm.get('comparator_tuning', ''), comparator_selected_on=fm.get('comparator_selected_on', ''),
            stronger_comparator_named_by_the_folder=fm.get('stronger_comparator_in_folder', ''),
            strong_comparators_in_table=oth.comparator.nunique(), strong_rows_in_table=len(oth), strong_rows_ahead=int(oth.ahead_h.sum()), strong_rows_behind=int(oth.behind_h.sum()),
            strongest_comparator_in_table=worst.comparator, strongest_comparator_class=worst.comparator_class, strongest_comparator_file=worst.source_file,
            difference_against_it=float(worst.delta_quantum_minus_comparator),
            standing_against_it='ahead' if worst.ahead_h == 1 else 'behind' if worst.behind_h == 1 else 'tie',
            another_comparator_is_stronger=int(worst.comparator != main.comparator),
            best_set_rows=len(best), best_set_rows_ahead=int(best.ahead_h.sum()), best_set_rows_behind=int(best.behind_h.sum()),
            rows_ahead=len(a), lead_main=float(main.delta_quantum_minus_comparator), lead_smallest=float(a.delta_quantum_minus_comparator.min()),
            lead_largest=float(a.delta_quantum_minus_comparator.max()), interval_lo=main.interval_lo, interval_hi=main.interval_hi))
    return pd.DataFrame(out)


def lead_settings(T):
    rows = []
    for key, g in T.groupby(['label_class', 'line', 'data_or_label', 'kernel_kind', 'regime'], sort=False):
        r = dict(zip(['label_class', 'line', 'data_or_label', 'kernel_kind', 'regime'], key))
        r.update(cells=len(g), rows_ahead=int(g.rows_ahead.sum()), metrics='; '.join(sorted(set(map(str, g.metric)))),
                 comparators='; '.join(sorted(set(map(str, g.comparator)))), smallest_lead=float(g.lead_smallest.min()), largest_lead=float(g.lead_largest.max()))
        for s in STATUS_ORDER:
            r['cells ' + s] = int((g.reading_status == s).sum())
        r['of the confirmed, on other seeds or splits'] = int((g.second_reading_on == 'other seeds or splits').sum())
        for v in ['yes', 'no', 'not established']:
            r['cells like for like: ' + v] = int((g.like_for_like == v).sum())
        r.update(cells_selection_mixed=int(g.selection_flag.astype(str).str.startswith('selection picked').sum()),
                 cells_selection_no_stored_weight=int(g.selection_flag.astype(str).str.startswith('no quantum member').sum()),
                 cells_selection_not_stored=int(g.selection_flag.isin(SEL_NOT).sum()),
                 cells_pooled=int((g.level == 'pooled').sum()), cells_in_V2=int(g.in_V2.sum()), cells_in_V3=int(g.in_V3.sum()),
                 cells_readme_artefact_corrected_or_superseded=int(g.readme_status.isin(['artefact', 'corrected', 'superseded']).sum()),
                 cells_not_a_plain_kernel_svm=int(g.not_plain_kernel_svm.sum()),
                 cells_family_cannot_register=int((g.smallest_reachable_holm_p >= ALPHA).sum()), smallest_family=int(g.family_size.min()), largest_family=int(g.family_size.max()))
        for v in ['ahead', 'tie', 'behind']:
            r['against the strongest comparator of the table: ' + v] = int((g.standing_against_it == v).sum())
        r.update(cells_with_a_best_set_row=int((g.best_set_rows > 0).sum()), cells_ahead_of_a_best_set=int((g.best_set_rows_ahead > 0).sum()),
                 cells_behind_a_best_set=int((g.best_set_rows_behind > 0).sum()))
        rows.append(r)
    return pd.DataFrame(rows)


def balance(L, M):
    """The mirror image: real and public labels against tuned, matched or best comparators, mis-scaled arms left out. L: paired block; M: the means-only pairings, beside."""
    pick = lambda t: t[t.comparator_class.isin(STRONG) & t.label_class.isin(['real', 'public']) & (t.mis_scaled_kernel == 0)]
    x, m = pick(L), pick(M)
    rows = []

    def row(vname, lc, kk, line, g, gm):
        dq = gm.delta_quantum_minus_comparator
        rows.append(dict(version=vname, label_class=lc, kernel_kind=kk, line=line, **cell_count(g), means_only_pairings=len(gm), means_only_ahead_on_mean=int((dq > 0).sum()),
                         means_only_behind_on_mean=int((dq < 0).sum())))
    ver = lambda t: [('V1 without the mis-scaled arms', t), ('V2', t[t.mixed_weight == 0]), ('V3', t[(t.mixed_weight == 0) & (t.earlier_files_experiment == 0)])]
    for (vname, xv), (_, mv) in zip(ver(x), ver(m)):
        for lc in ['real', 'public']:
            g, gm = xv[xv.label_class == lc], mv[mv.label_class == lc]
            for kk in ['all', 'pure quantum', 'hybrid']:
                gk, gmk = (g, gm) if kk == 'all' else (g[g.kernel_kind == kk], gm[gm.kernel_kind == kk])
                row(vname, lc, kk, 'all', gk, gmk)
                row(vname, lc, kk, 'all, without the readers whose quantum side is not a plain kernel SVM and the arms without a two-qubit gate',
                    gk[(gk.not_plain_kernel_svm == 0) & (gk.product_circuit == 0)], gmk[(gmk.not_plain_kernel_svm == 0) & (gmk.product_circuit == 0)])
                for cc in STRONG:
                    row(vname, lc, kk, 'all, comparator class: ' + cc, gk[gk.comparator_class == cc], gmk[gmk.comparator_class == cc])
                if kk != 'all':
                    for ln in sorted(set(gk.line) | set(gmk.line)):
                        row(vname, lc, kk, ln, gk[gk.line == ln], gmk[gmk.line == ln])
    return pd.DataFrame(rows)

# ---------------------------------------------------------------- amendment 6, point 4: related readings of the lead cells under a looser key
HK = '2026-11_method_hybrid_kernels_pqk/'
Q412_FILES = [HK + 'c3_contrasts.csv', HK + 'c12_contrasts.csv', HK + 'h2_contrasts.csv']   # their "label=" cells pool q 4, 8, 12
ARM_ALIAS = {'qsvm_rule (exact)': 'qsvm_C1_rule'}            # the finite-shot exact arm is the scale arm at C = 1 with the rule bandwidth
REPL_ORDER = ['contradicted', 'replicated on new data', 'repeated on the same data only', 'not repeated']


def regime_of_cell(cell, source_file):
    """(lowest q, highest q, size) of a cell text; q is None where the text holds none; size is the number of training rows where the text gives one, else 'full'."""
    c = str(cell)
    size = 'full'
    m = re.search(r'ntrain ?= ?(\w+)', c)
    if m:
        size = 'ntrain ' + m.group(1)
    else:
        m = re.search(r'(?<![A-Za-z])N ?= ?(\w+)', c)
        if m and m.group(1) != 'full':
            size = 'N ' + m.group(1)
    if c.startswith('label=') and source_file in Q412_FILES:
        return 4, 12, size
    m = re.search(r'small\(([\d, ]+)\)', c) or re.search(r'mean over q ([\d, and]+)', c)
    if m:
        qs = [int(v) for v in re.findall(r'\d+', m.group(1))]
        return min(qs), max(qs), size
    m = re.search(r'(?<![A-Za-z])q ?=? ?(\d+) ?- ?(\d+)', c)
    if m:
        return int(m.group(1)), int(m.group(2)), size
    m = re.findall(r'(?<![A-Za-z])q ?=? ?(\d+)(?![\d-])', c)
    if len(m) == 1:
        return int(m[0]), int(m[0]), size
    return None, None, (size if size != 'full' else 'text: ' + c)


def in_regime(lead, row):
    """Same size, and the q of the row inside the q of the lead (a lead without q in its text is matched on the size alone)."""
    if lead[2] != row[2]:
        return False
    if lead[0] is None:
        return True
    return row[0] is not None and lead[0] <= row[0] and row[1] <= lead[1]


def metric_key(m):
    m = str(m).lower()
    m = m[5:] if m.startswith('test_') else m
    return {'accuracy': 'acc'}.get(m, m)


def cell_prefix(cell):
    m = re.match(r'(sample=[^ ]+( \d-\d)?)', str(cell))
    return m.group(1) if m else ''


def related_readings(L, ST, units):
    """The related readings of every lead cell and its replication status, from the data units alone (amendment 6, point 4)."""
    L = L.copy()
    parts = L.cell_key.str.split('|')
    L['qrole'], L['crole'] = parts.str[5], parts.str[6]
    L['rg'] = [regime_of_cell(c, f) for c, f in zip(L.cell, L.source_file)]
    L['mk'] = L.metric.map(metric_key)
    L['arm_a'] = L.quantum_arm.map(lambda v: ARM_ALIAS.get(v, v))
    L['lab'] = L.data_or_label.astype(str).replace({'ins': 'insurance'})
    U = {(u['source_file'], u['protocol'], u['cell_prefix']): u for u in units}
    contains, overlaps = {}, {}
    for u in units:
        contains.setdefault(u['data_unit'], set()).update(u.get('contains') or [])
        overlaps.setdefault(u['data_unit'], set()).update(u.get('overlaps') or [])

    def inside(big, small, seen=None):
        seen = seen or set()
        for v in contains.get(big, ()):
            if v == small or (v not in seen and inside(v, small, seen | {v})):
                return True
        return False

    def unit(r):
        # amendment 11, note of 22 Nov 2026: the reading groups of run 17 have no cell prefix (the c2c draw prefix of amendment 6 does not apply to them)
        return U.get((r.source_file, r.protocol, "" if r.source_file == QRP_FILE else cell_prefix(r.cell)))

    def relation(ua, ub):
        """How the data of reading b stand to the data of reading a."""
        for u_ in (ub, ua):                             # amendment 11, point 2: run 17 states how its readings stand to the stored cells
            if u_ is not None and u_.get('relation_to_the_lead_cell'):
                return u_['relation_to_the_lead_cell']
        if ua is None or ub is None:
            return 'not established (counted as the same data)'
        a_, b_ = ua['data_unit'], ub['data_unit']
        if a_ == b_:
            return 'same data'
        if inside(a_, b_):
            return 'part of the same data'
        if inside(b_, a_):
            return 'contains the same data'
        if b_ in overlaps.get(a_, ()) or a_ in overlaps.get(b_, ()):
            return 'new data, shares rows'
        return 'new data'

    own = lambda r: r.source_file == QRP_FILE
    hs = lambda r: float(r.holm_stored_in_source) if not pd.isna(r.holm_stored_in_source) else np.nan
    AH = lambda r: int(hs(r) < 0.05 and r.delta_quantum_minus_comparator > 0) if own(r) else int(r.ahead_h == 1)
    BH = lambda r: int(hs(r) < 0.05 and r.delta_quantum_minus_comparator < 0) if own(r) else int(r.behind_h == 1)
    stand = lambda r: 'ahead' if AH(r) else 'behind' if BH(r) else 'no test' if pd.isna(r.p_two_sided) else 'tie'
    qrp = pd.read_csv(os.path.join(RES, QRP_FILE)) if os.path.exists(os.path.join(RES, QRP_FILE)) else None
    if qrp is not None:
        assert hashlib.md5(open(os.path.join(RES, QRP_FILE), 'rb').read()).hexdigest() == QRP_MD5, 'qrp_cells.csv is not the pinned one'
    L['sfx'] = L.cell_key.map(qrp_suffix)
    LQ = L[L.source_file == QRP_FILE]
    L = L[L.source_file != QRP_FILE]
    rel_rows, add = [], []
    for s in ST.itertuples():
        M = L.loc[s.main_row]
        x = L[(L.lab == M.lab) & (L.encoder.astype(str) == str(M.encoder)) & L.rg.map(lambda g: in_regime(M.rg, g)) & (L.mk == M.mk)
              & ((L.arm_a == M.arm_a) | (L.qrole == M.qrole)) & ((L.comparator == M.comparator) | (L.crole == M.crole))]
        x = x[x.index != M.name]
        xq = LQ[LQ.sfx == qrp_suffix(s.cell_key)]           # amendment 11, point 2: the readings of run 17 of this cell, by its key
        if qrp is not None:
            exp = qrp[qrp.cell_key == s.cell_key]
            assert len(xq) <= len(exp), (s.cell_key, len(xq), len(exp))     # count 1 holds every reading, count 2 the first readings only
            for r in xq.itertuples():
                tr = str(r.cell_key).split('|')[4] == 'train_only'
                e_ = exp[(exp.reading == r.protocol) & ((exp.scaling == 'train_only') == tr)]
                assert len(e_) == 1 and stand(r) == str(e_.standing_two_sided_holm.iloc[0]), (s.cell_key, r.protocol)
        x = pd.concat([x, xq]) if len(xq) else x
        um = unit(M)
        used = []
        for r in x.itertuples():
            ur = unit(r)
            skip = bool(ur and ur.get('not_used_for_status'))
            rl = relation(um, ur)
            rel_rows.append(dict(
                lead_cell_key=s.cell_key, lead_label=M.data_or_label, lead_encoder=M.encoder, lead_cell=M.cell, lead_metric=M.metric, lead_quantum_arm=M.quantum_arm,
                lead_comparator=M.comparator, lead_source_file=M.source_file, lead_protocol=M.protocol, lead_data_unit=um['data_unit'] if um else 'not established',
                source_file=r.source_file, protocol=r.protocol, cell=r.cell, quantum_arm=r.quantum_arm, comparator=r.comparator, n_seeds=int(r.n_seeds), reading_kind=r.reading_kind,
                same_cell_key=int(r.cell_key == s.cell_key), data_unit=ur['data_unit'] if ur else 'not established', relation_to_the_main_row=rl,
                delta_quantum_minus_comparator=float(r.delta_quantum_minus_comparator),
                family_size=(int(qrp.family_size[(qrp.cell_key == s.cell_key) & (qrp.reading == r.protocol)].iloc[0]) if own(r) else int(r.family_size_v)),
                p_holm=(hs(r) if own(r) else '' if pd.isna(r.p_holm_v) else float(r.p_holm_v)),
                correction=('the preregistered family of the source (amendment 11)' if own(r) else 'the family of the census'),
                standing=stand(r), without_a_test=int(pd.isna(r.p_two_sided)),
                readme_presents_as=ur.get('readme_presents_as', '') if ur else 'not established', readme_quote=ur.get('readme_quote', '') if ur else '',
                same_fits_as=ur.get('same_fits_as', '') if ur else '', what_differs_from_the_first_reading=ur.get('what_differs_from_the_first_reading', '') if ur else '',
                used_for_status=int(not skip), not_used_because=(ur.get('not_used_for_status') or '') if ur else ''))
            if not skip:
                used.append((r, ur, rl))
        ahead = [(M, um)] + [(r, ur) for r, ur, _ in used if AH(r)]
        new_pair = any(relation(ua, ub).startswith('new data') for i, (_, ua) in enumerate(ahead) for _, ub in ahead[i + 1:])
        if any(BH(r) for r, _, _ in used):
            status = REPL_ORDER[0]
        elif new_pair:
            status = REPL_ORDER[1]
        elif len(ahead) > 1:
            status = REPL_ORDER[2]
        else:
            status = REPL_ORDER[3]
        new_ = [r for r, _, rl in used if rl.startswith('new data')]
        same_ = [r for r, _, rl in used if not rl.startswith('new data')]
        tie = lambda r: (AH(r) == 0) and (BH(r) == 0) and not pd.isna(r.p_two_sided)
        cnt = lambda rows: (f'{len(rows)}: {sum(AH(r) for r in rows)} ahead, {sum(tie(r) for r in rows)} tie, {sum(BH(r) for r in rows)} behind, '
                            f'{sum(pd.isna(r.p_two_sided) for r in rows)} without a test')
        add.append(dict(cell_key=s.cell_key, replication_status=status, related_readings=len(x), related_readings_used=len(used),
                        related_on_new_data=cnt(new_), related_on_the_same_data=cnt(same_),
                        related_on_new_data_ahead=sum(AH(r) for r in new_), related_on_new_data_tie=sum(tie(r) for r in new_),
                        related_on_new_data_without_a_test=sum(pd.isna(r.p_two_sided) for r in new_),
                        related_on_new_data_behind=sum(BH(r) for r in new_), related_on_the_same_data_ahead=sum(AH(r) for r in same_),
                        related_presented_as_replication_by_the_readme=sum(1 for r, ur, _ in used if ur and ur.get('readme_presents_as') == 'replication on new data'),
                        of_these_ahead=sum(1 for r, ur, _ in used if ur and ur.get('readme_presents_as') == 'replication on new data' and AH(r)),
                        related_files='; '.join(dict.fromkeys(v.replace('2026-11_', '') for v in x.source_file)),
                        main_data_unit=um['data_unit'] if um else 'not established', main_readme_presents_as=um.get('readme_presents_as', '') if um else ''))
    return pd.DataFrame(rel_rows), pd.DataFrame(add)


def second_reading(ST, second):
    """Agreement of the second reading with the status table, item by item (amendment 6, point 5). Nothing is settled here."""
    S2 = {r['cell_key']: r for r in second}
    low = lambda v: str(v).strip().lower()
    rows = []
    for s in ST.itertuples():
        r = S2.get(s.cell_key)
        if r is None:
            rows.append(dict(cell_key=s.cell_key, item='all', first_reading='', second_reading='no second reading returned', agree=0))
            continue
        first_tuned = 'tuned or matched' if s.comparator_class in STRONG else 'untuned'
        second_tuned = 'tuned or matched' if low(r.get('comparator_kind')) in ('tuned', 'matched set') else low(r.get('comparator_kind'))
        items = [('like for like', s.like_for_like, low(r.get('like_for_like')), s.what_differs, r.get('what_differs', '')),
                 ('comparator tuned, matched or untuned', first_tuned, second_tuned, f'{s.comparator_class}: {s.comparator_tuning}', f"{r.get('comparator_kind', '')}: {r.get('comparator_tuning', '')}"),
                 ('README status', s.readme_status, low(r.get('readme_status')), s.readme_quote, r.get('readme_quote', '')),
                 ('standing against the strongest comparator', s.standing_against_it, low(r.get('standing_against_it')),
                  f'{s.strongest_comparator_in_table} ({s.difference_against_it:+.4f})', f"{r.get('strongest_comparator', '')} ({r.get('difference_against_it', '')})")]
        for name, a_, b_, da, db in items:
            rows.append(dict(cell_key=s.cell_key, reader=r.get('reader', ''), label=s.data_or_label, encoder=s.encoder, cell=s.cell, metric=s.metric, quantum_arm=s.quantum_arm,
                             comparator=s.comparator, item=name, first_reading=a_, second_reading=b_, agree=int(low(a_) == low(b_)), first_detail=da, second_detail=db,
                             doubts_of_the_second_reader=r.get('doubts', '')))
        same_comp = low(s.strongest_comparator_in_table) == low(r.get('strongest_comparator'))
        rows.append(dict(cell_key=s.cell_key, reader=r.get('reader', ''), label=s.data_or_label, encoder=s.encoder, cell=s.cell, metric=s.metric, quantum_arm=s.quantum_arm,
                         comparator=s.comparator, item='strongest comparator named (beside the standing)', first_reading=s.strongest_comparator_in_table,
                         second_reading=r.get('strongest_comparator', ''), agree=int(same_comp), first_detail=s.strongest_comparator_file, second_detail=r.get('strongest_comparator_file', ''),
                         doubts_of_the_second_reader=''))
    return pd.DataFrame(rows)



def main():
    raw = open(SRC, 'rb').read()
    text = gzip.decompress(raw)
    md5_gz, md5_text = hashlib.md5(raw).hexdigest(), hashlib.md5(text).hexdigest()
    assert md5_text == SRC_TEXT_MD5, f'the content of the input changed: {md5_text}'
    if md5_gz != SRC_GZ_MD5:
        print(f'note: the compressed file has md5 {md5_gz}, not the pinned one; its content is the pinned one (another zlib)')
    d = pd.read_csv(io.BytesIO(text), low_memory=False)
    for c in ['protocol', 'note', 'runbook_before_run', 'first_reading_source', 'new_kernel_kind', 'quantum_side_kind', 'new_quantum_weighted', 'new_comparator_weighted',
              'selection_status', 'selection_rule_kind', 'selection_picks', 'selection_read_from']:
        d[c] = d[c].fillna('')
    assert set(d.label_class) <= set(LABEL_CLASSES), set(d.label_class)
    d['pooled_cell'] = d.new_pooled_cell.fillna(0).astype(int)
    d = flags(d)
    is_new = (d.census_version != V_STORED)
    assert (d.reading_class[~is_new] == 'stored').all() and set(d.reading_class[is_new]) <= {'first reading', 'repeat reading'}
    assert set(d.kernel_kind) <= {'pure quantum', 'hybrid'}, set(d.kernel_kind)
    NOT = pd.read_csv(os.path.join(HERE, 'lca_not_counted.csv.gz'), low_memory=False)
    assert NOT.source_file.map(TIMES_GROUP).notna().all()
    CHECK = []

    # ---- check A: the stored script itself, run into a temporary folder, writes the stored files
    tmp = os.path.join(HERE, '_lca_tmp_stored_census')
    if os.path.isdir(tmp):
        shutil.rmtree(tmp)
    os.makedirs(tmp)
    with contextlib.redirect_stdout(io.StringIO()):
        LC.main(tmp)
    listed = dict((ln.split()[1].lstrip('./'), ln.split()[0]) for ln in open(os.path.join(STORED_DIR, 'checksums.md5')) if ln.strip())
    written = sorted(os.listdir(tmp))
    assert written == sorted(k for k in listed if k.startswith('census_') or k == 'summary.md'), written
    for name in written:
        got = md5_file(os.path.join(tmp, name))
        CHECK.append(dict(check='stored lead_census.py run again: md5 of the file it writes', item=name, stored=listed[name], here=got, agree=int(got == listed[name])))
    shutil.rmtree(tmp)
    # ---- check B: the stored rows of the extended table are the stored table, and give the stored census
    assert md5_file(LC.SRC) == LC.SRC_MD5
    a = pd.read_csv(LC.SRC)
    b = d.loc[~is_new, STORED_COLS].reset_index(drop=True)
    assert list(a.columns) == STORED_COLS and len(a) == len(b)
    for c in ['protocol', 'note']:
        a[c] = a[c].fillna('')
    same = ((a == b) | (a.isna() & b.isna())).all(axis=1)
    CHECK.append(dict(check='stored rows of the extended table equal the stored advantages_cells.csv', item='rows that differ', stored=0, here=int((~same).sum()), agree=int(same.all())))
    stored_tot = pd.read_csv(os.path.join(STORED_DIR, 'census_versions.csv'))
    VS = versions(d[~is_new])
    for name in VERSION_NAMES:
        got = LC.count(VS[name])
        ref = stored_tot[stored_tot.version == name].iloc[0]
        for k, v in got.items():
            CHECK.append(dict(check='stored census_versions.csv against the stored rows here', item=f'{name.split(" ")[0]} {k}', stored=int(ref[k]), here=int(v), agree=int(int(ref[k]) == int(v))))
    CK = pd.DataFrame(CHECK)
    CK.to_csv(os.path.join(HERE, 'lca_census_stored_check.csv'), index=False)
    print(f'stored rows: {len(VS[VERSION_NAMES[0]])} contrasts; checks that agree: {int(CK.agree.sum())} of {len(CK)}')
    if not CK.agree.all():
        print(CK[CK.agree == 0].to_string(index=False))
        sys.exit('STOP: the stored census is not reproduced on the stored rows; no new count is a result (see lca_census_stored_check.csv)')

    # ---- the stored paragraph of the paper, from the stored rows with the stored expression (amendment 5, point 9)
    PAR = paragraph(VS[VERSION_NAMES[0]], S_STORED + ', stored expression for the one-sided p', 'V1')
    pg = lambda grp, lc='all', kk='all': next(r for r in PAR if r['comparator_group'] == grp and r['label_class'] == lc and r['kernel_kind'] == kk)
    SR = 'stored definition of real labels: all but the planted-signal controls'
    exp = [('contrasts ahead after Holm', 462, pg('all comparators')['ahead_after_holm']), ('contrasts behind after Holm', 351, pg('all comparators')['behind_after_holm']),
           ('leads against untuned comparators', 343, pg('untuned comparators')['ahead_after_holm']),
           ('of them of the mis-scaled kernel', 43, pg('untuned comparators')['ahead_after_holm_of_a_mis_scaled_arm']),
           ('leads against tuned or matched classical models', 119, pg('tuned or matched classical')['ahead_after_holm']),
           ('of them on real labels (stored definition)', 40, pg('tuned, matched or best', SR)['ahead_after_holm']),
           ('leads against the best of a tuned classical set', 0, pg('best of a tuned classical set')['ahead_after_holm']),
           ('contrasts against the best of a tuned classical set', 74, pg('best of a tuned classical set')['contrasts']),
           ('leads on real labels of a pure quantum kernel', 3, pg('tuned, matched or best', SR, 'pure quantum')['ahead_after_holm']),
           ('such contrasts of a pure quantum kernel', 2538, pg('tuned, matched or best', SR, 'pure quantum')['contrasts']),
           ('of them behind', 171, pg('tuned, matched or best', SR, 'pure quantum')['behind_after_holm']),
           ('leads on real labels of a hybrid kernel', 37, pg('tuned, matched or best', SR, 'hybrid')['ahead_after_holm']),
           ('such contrasts of a hybrid kernel', 744, pg('tuned, matched or best', SR, 'hybrid')['contrasts']),
           ('of them behind', 26, pg('tuned, matched or best', SR, 'hybrid')['behind_after_holm']),
           ('largest hybrid lead in F1 or AUC, rounded to 3 decimals', 0.019, round(float(pg('tuned, matched or best', SR, 'hybrid')['largest_lead_in_f1_or_auc']), 3))]
    PCK = pd.DataFrame([dict(number_of_the_stored_paragraph=k, in_the_paragraph=v, from_the_stored_rows_here=g, agree=int(v == g)) for k, v, g in exp])
    PCK.to_csv(os.path.join(HERE, 'lca_paragraph_stored_check.csv'), index=False)
    print(f'stored paragraph: {int(PCK.agree.sum())} of {len(PCK)} numbers agree')

    # ---- amendment 5, point 1: from here on every count uses the exact relation for a complemented one-sided p
    d['p_two_sided_stored_expression'] = d.p_two_sided
    d['p_two_sided'] = d.p_two_sided_exact
    d['p_holm_family'] = d.p_holm_family_exact
    n_changed = int((~np.isclose(d.p_two_sided_stored_expression, d.p_two_sided, rtol=0, atol=0, equal_nan=True)).sum())
    assert n_changed <= int(d.one_sided_p_against.notna().sum())
    VSX = versions(d[~is_new])                              # the stored rows under the exact relation

    # ---- amendment 7, point 2: from here on the class of a comparator is what it is, not what its name says
    CLASS_DOC = json.load(open(os.path.join(HERE, 'lca_comparator_classes.json'), encoding='utf-8'))['classes']
    d['comparator_class_stored_rule'] = d.comparator_class
    d['comparator_class'] = d.comparator_class_what_it_is
    chg = []
    vs1, vx1 = VS[VERSION_NAMES[0]], LC.with_holm(d)
    for cdoc in CLASS_DOC:
        if cdoc['changed'] != 'yes':
            continue
        for scope, x in [('stored rows, with the stored expression and the stored Holm values', vs1), ('complete version, every counted row (both blocks)', vx1)]:
            g = x[(x.source_file == cdoc['source_file']) & (x.comparator == cdoc['comparator']) & (x.comparator_class_what_it_is == cdoc['class_by_what_it_is'])
                  & x.protocol.astype(str).str.endswith(cdoc.get('protocol_ends_with') or '')]       # only the rows whose class changes
            if len(g):
                chg.append(dict(source_file=cdoc['source_file'], comparator=cdoc['comparator'], class_by_the_name_rule=cdoc['class_by_the_name_rule'],
                                class_by_what_it_is=cdoc['class_by_what_it_is'], what_it_is=cdoc['what_it_is'], evidence=cdoc['evidence'], scope=scope, **LC.count(g)))
    CHG = pd.DataFrame(chg)
    CHG.to_csv(os.path.join(HERE, 'lca_class_changes.csv'), index=False)
    # ---- amendment 9, point 3: the better of two tunings is a tuned comparator; its rows under the other class, for the README
    oth = []
    for cdoc in CLASS_DOC:
        if not cdoc.get('class_under_the_other_reading'):
            continue
        g = vx1[(vx1.source_file == cdoc['source_file']) & (vx1.comparator == cdoc['comparator'])]
        for mo_, block_ in [(0, 'paired contrasts'), (1, 'pairings stored as means only')]:
            gg = g[g.means_only == mo_]
            if len(gg):
                assert set(gg.comparator_class) == {cdoc['class_by_what_it_is']}
                oth.append(dict(source_file=cdoc['source_file'], comparator=cdoc['comparator'], class_counted=cdoc['class_by_what_it_is'],
                                class_under_the_other_reading=cdoc['class_under_the_other_reading'], note=cdoc['note'], block=block_, **LC.count(gg)))
    OTH = pd.DataFrame(oth)
    OTH.to_csv(os.path.join(HERE, 'lca_class_other_reading.csv'), index=False)

    # ---- amendment 6, point 1: the headline is the block of paired contrasts; the pairings stored as means only are a block of their own
    assert d.groupby(FAM, dropna=False).means_only.nunique().max() == 1, 'a family holds paired rows and means-only rows'
    dall = d
    dm = dall[dall.means_only == 1]                         # means-only block
    d = dall[dall.means_only == 0]                          # paired block: every count below, unless it says means only
    is_new = (d.census_version != V_STORED)
    dm_first = dm[dm.reading_class != 'repeat reading']     # pairings on cells that no paired row reads (the means-only rows come last in the order)
    assert not set(dm_first.cell_key) & set(d.cell_key)

    # ---- count 1 (root) and count 2 (distinct_cells/): the files of the stored census, for the paired block
    nw = d[is_new]
    TOT1, CLS1, SUB1, FULL1, L1 = census_files(d, HERE, check_whole_families=True)
    first = d[d.reading_class != 'repeat reading']
    split = nw.groupby(FAM).reading_class.nunique()
    n_split = int((split > 1).sum())
    TOT2, CLS2, SUB2, FULL2, L2 = census_files(first, D2, check_whole_families=False)
    # the stored five-experiment table must come out of the stored rows as stored
    ref = pd.read_csv(os.path.join(STORED_DIR, 'census_full_size_mimic.csv'))
    vs_full = []
    for name, x in VS.items():
        allm = np.zeros(len(x), bool)
        for label, f in LC.FULL_SIZE_MIMIC.items():
            m = f(x).to_numpy()
            allm |= m
            vs_full.append(dict(version=name, experiment=label, **LC.count(x[m])))
        vs_full.append(dict(version=name, experiment='all five', **LC.count(x[allm])))
    assert (pd.DataFrame(vs_full).astype(str) == ref.astype(str)).all().all()

    # ---- scopes side by side (V1 to V3r), and the two censuses of the paper table
    plain, entangled = d.not_plain_kernel_svm == 0, d.product_circuit == 0
    plain2, entangled2 = first.not_plain_kernel_svm == 0, first.product_circuit == 0
    scopes = {S_STORED + ', exact relation for the one-sided p': d[~is_new], S_ALL: d, S_FIRST: first, S_NEW: nw, S_NEWFIRST: nw[nw.reading_class == 'first reading'],
              'count 1 without the readers whose quantum side is not a plain kernel SVM': d[plain],
              'count 2 without the readers whose quantum side is not a plain kernel SVM': first[plain2],
              'count 1 without the arms that have no two-qubit gate (new rows)': d[entangled],
              'count 2 without the arms that have no two-qubit gate (new rows)': first[entangled2],
              'count 1 without the flagged readers and the arms without a two-qubit gate': d[plain & entangled],
              'count 2 without the flagged readers and the arms without a two-qubit gate': first[plain2 & entangled2],
              'count 1 without the rows whose selection picked a classical member in some fits': d[d.selection_status != SEL_MIXED],
              'count 2 without the rows whose selection picked a classical member in some fits': first[first.selection_status != SEL_MIXED],
              'count 1 without the rows of weighting arms with no quantum member with a stored weight in some fits': d[d.selection_status != SEL_NOW],
              'count 2 without the rows of weighting arms with no quantum member with a stored weight in some fits': first[first.selection_status != SEL_NOW],
              'count 1 without the rows of selecting or weighting arms whose pick or weight is not stored': d[~d.selection_status.isin(SEL_NOT)],
              'count 2 without the rows of selecting or weighting arms whose pick or weight is not stored': first[~first.selection_status.isin(SEL_NOT)],
              'count 1 without every flagged selection row': d[~d.selection_status.isin(SEL_FLAGGED)],
              'count 2 without every flagged selection row': first[~first.selection_status.isin(SEL_FLAGGED)],
              S_MEANS: dm, S_MEANS2: dm_first,
              S_MEANS + ', without every flagged selection row': dm[~dm.selection_status.isin(SEL_FLAGGED)],
              S_MEANS + ', without the flagged readers and the arms without a two-qubit gate': dm[(dm.not_plain_kernel_svm == 0) & (dm.product_circuit == 0)]}
    rows = [dict(scope=S_STORED + ', stored expression for the one-sided p (as stored)', version=name, **LC.count(v)) for name, v in VS.items()]
    for scope, x in scopes.items():
        for name, v in versions(x).items():
            rows.append(dict(scope=scope, version=name, **LC.count(v)))
    SC = pd.DataFrame(rows)
    SC.to_csv(os.path.join(HERE, 'lca_census_versions.csv'), index=False)
    TM1 = pd.DataFrame([dict(version=name, **LC.count(v)) for name, v in versions(dm).items()])
    TM2 = pd.DataFrame([dict(version=name, **LC.count(v)) for name, v in versions(dm_first).items()])
    pd.concat([TM1.assign(block=S_MEANS), TM2.assign(block=S_MEANS2)])[['block'] + list(TM1.columns)].to_csv(os.path.join(HERE, 'census_versions_means_only.csv'), index=False)
    both = pd.concat([pd.read_csv(os.path.join(STORED_DIR, 'census_versions.csv')).assign(census='stored version, 11 Nov 2026 (24 files)'),
                      pd.DataFrame([dict(version=name, **LC.count(v)) for name, v in VSX.items()]).assign(
                          census='stored version, its 10,049 rows with the exact relation for the one-sided p'),
                      TOT1.assign(census='complete version, 21 Nov 2026, paired contrasts, every reading'),
                      TOT2.assign(census='complete version, 21 Nov 2026, paired contrasts, distinct cells'),
                      TM1.assign(census='beside it, not in the headline: pairings stored as means only, every pairing'),
                      TM2.assign(census='beside it, not in the headline: pairings stored as means only, on cells that no paired row reads')])
    both[['census'] + list(TOT1.columns)].to_csv(os.path.join(HERE, 'census_versions_both.csv'), index=False)
    # the means-only block by label class, comparator class and kind of kernel, in both counts and every version
    mrows = []
    for cname, xm in [(S_MEANS, dm), (S_MEANS2, dm_first)]:
        for name, v in list(versions(xm).items())[:3]:
            for (lc, cc, kk), g in v.groupby(['label_class', 'comparator_class', 'kernel_kind'], sort=True):
                mrows.append(dict(block=cname, version=name.split(' ')[0], label_class=lc, comparator_class=cc, kernel_kind=kk, **LC.count(g)))
            for (lc, kk), g in v.groupby(['label_class', 'kernel_kind'], sort=True):
                mrows.append(dict(block=cname, version=name.split(' ')[0], label_class=lc, comparator_class='all', kernel_kind=kk, **LC.count(g)))
                mrows.append(dict(block=cname, version=name.split(' ')[0], label_class=lc, comparator_class='tuned, matched or best', kernel_kind=kk,
                                  **LC.count(g[g.comparator_class.isin(STRONG)])))
            mrows.append(dict(block=cname, version=name.split(' ')[0], label_class='all', comparator_class='all', kernel_kind='all', **LC.count(v)))
    MCL = pd.DataFrame(mrows)
    MCL.to_csv(os.path.join(HERE, 'census_by_class_means_only.csv'), index=False)

    # ---- breakdowns of the new rows
    cols_key = [('label_kind', 'lca_census_by_label_kind.csv'), ('encoder', 'lca_census_by_encoder.csv'), ('census_stage', 'lca_census_by_stage.csv'),
                ('line', 'lca_census_by_line.csv')]
    for col, name in cols_key:
        out = []
        for scope in [S_ALL, S_FIRST]:
            x = L1 if scope == S_ALL else L2
            for key, g in x.assign(**{col: x[col].fillna('(none)')}).groupby(col, sort=True):
                out.append(dict(scope=scope, **{col: key}, **LC.count(g)))
        pd.DataFrame(out).to_csv(os.path.join(HERE, name), index=False)
    n1 = L1[L1.census_version != V_STORED]
    src = [dict(census_stage=g.census_stage.iloc[0], commit_group=g.commit_group.iloc[0], source_folder=folder, source_file=sf, reading_class=rc,
                run_status=g.run_status.iloc[0], label_kind='; '.join(sorted(set(g.label_kind))), **LC.count(g))
           for (folder, sf, rc), g in n1.groupby(['source_folder', 'source_file', 'reading_class'], sort=False)]
    SRCT = pd.DataFrame(src)
    SRCT.to_csv(os.path.join(HERE, 'lca_census_new_by_source.csv'), index=False)
    pd.DataFrame([dict(reading_class=rc, reading_kind=k, **LC.count(g)) for (rc, k), g in n1.groupby(['reading_class', 'reading_kind'], sort=False)]
                 ).to_csv(os.path.join(HERE, 'lca_census_new_by_reading.csv'), index=False)

    # ---- what the stored version left out, by the first commit of the source file (amendment 3, point 10)
    LM = lead_columns(LC.with_holm(dm))                     # the means-only block (no row has a p)
    left = []
    names = {'A': 'A: file committed before 11 Nov 2026 16:35', 'B': 'B: file committed 11 Nov 2026, 16:35 to 17:35', 'C': 'C: file committed after the stored table was written'}
    for grp in ['A', 'B', 'C']:
        g = n1[n1.commit_group == grp]
        gm = LM[LM.commit_group == grp]
        nc = NOT[NOT.source_file.map(TIMES_GROUP) == grp]
        for sub, x in [('all', g), ('real labels (clinical, administrative, public)', g[g.real_label == 1]), ('engineered labels', g[g.label_kind == 'engineered']),
                       ('planted, permuted or synthetic controls', g[g.label_kind.isin(['planted', 'permuted', 'synthetic'])]),
                       ('real labels, tuned, matched or best classical comparator', g[(g.real_label == 1) & g.comparator_class.isin(STRONG)]),
                       ('label class real (clinical or administrative labels)', g[g.label_class == 'real']), ('label class public', g[g.label_class == 'public']),
                       ('label class real, tuned, matched or best classical comparator', g[(g.label_class == 'real') & g.comparator_class.isin(STRONG)]),
                       ('first readings only', L2[(L2.census_version != V_STORED) & (L2.commit_group == grp)]),   # with the Holm values of count 2
                       ('beside it, not in the headline: pairings stored as means only', gm),
                       ('beside it: pairings stored as means only, label class real', gm[gm.label_class == 'real']),
                       ('beside it: pairings stored as means only, on cells that no paired row reads', gm[gm.reading_class != 'repeat reading'])]:
            left.append(dict(commit_group=names[grp], subset=sub, files=x.source_file.nunique(), folders=x.source_folder.nunique(), **LC.count(x),
                             cells_ahead_after_holm=x.cell_key[x.ahead_h == 1].nunique(), cells_behind_after_holm=x.cell_key[x.behind_h == 1].nunique(),
                             not_counted_duplicates=int(nc.not_counted_reason.str.startswith('duplicate').sum()) if sub == 'all' else '',
                             not_counted_pooled_copies=int(nc.not_counted_reason.str.startswith('pooled').sum()) if sub == 'all' else '',
                             not_counted_set_aside=int(nc.not_counted_reason.str.startswith('set aside').sum()) if sub == 'all' else ''))
    pd.DataFrame(left).to_csv(os.path.join(HERE, 'lca_left_out.csv'), index=False)

    # ---- the lists (count 1): leads by row and by cell, new rows ahead on the mean, new rows behind after Holm
    L1['family_size_v'] = L1.family_size_v.astype(int)
    lead_rows = L1[L1.ahead_h == 1]
    lead_rows[LIST_COLS].to_csv(os.path.join(HERE, 'lca_leads.csv'), index=False)
    n1 = L1[L1.census_version != V_STORED]
    iv = n1[n1.p_two_sided.isna() & (n1.delta_quantum_minus_comparator > 0) & (n1.interval_lo > 0)]
    pd.concat([n1[n1.ahead_h == 1].assign(lead_kind='ahead after Holm in the family'),
               iv.assign(lead_kind='interval above 0, no p stored (not a lead by the census rule)')])[['lead_kind'] + LIST_COLS].to_csv(
        os.path.join(HERE, 'lca_new_leads.csv'), index=False)
    BC = by_cell(L1)
    BC.to_csv(os.path.join(HERE, 'lca_leads_by_cell.csv'), index=False)
    by_cell(L2).to_csv(os.path.join(D2, 'lca_leads_by_cell.csv'), index=False)
    n1[n1.delta_quantum_minus_comparator > 0][LIST_COLS + ['ahead_h']].to_csv(os.path.join(HERE, 'lca_new_ahead_on_mean.csv'), index=False)
    n1[n1.behind_h == 1][LIST_COLS].to_csv(os.path.join(HERE, 'lca_new_behind_after_holm.csv'), index=False)

    # ---- amendment 5, points 6 to 9: status of the leads on real and public labels, settings, the mirror image, the paragraph
    FACTS = {(f['source_file'], f['quantum_arm'], f['comparator']): f for f in json.load(open(os.path.join(HERE, 'lca_pair_facts.json'), encoding='utf-8'))['facts']}
    UNITS = []
    for uname in sorted(f for f in os.listdir(HERE) if f.startswith('lca_reading_units') and f.endswith('.json')):
        UNITS += json.load(open(os.path.join(HERE, uname), encoding='utf-8'))['units']
    ST = lead_status(L1, FACTS)
    REL, RST = related_readings(L1, ST, UNITS)             # amendment 6, point 4
    ST = ST.merge(RST, on='cell_key', how='left', validate='one_to_one')
    ST['means_only_pairings_of_the_cell'] = ST.cell_key.map(dm.groupby('cell_key').size()).fillna(0).astype(int)
    ST.drop(columns='main_row').to_csv(os.path.join(HERE, 'lca_lead_status.csv'), index=False)
    REL.to_csv(os.path.join(HERE, 'lca_lead_related.csv'), index=False)
    CAND = ST[ST.standing_against_it == 'ahead'].drop(columns='main_row')
    CAND.to_csv(os.path.join(HERE, 'lca_lead_candidates.csv'), index=False)
    qrp_path = os.path.join(RES, QRP_FILE)
    if os.path.exists(qrp_path):                       # amendment 11, point 4: the readings of run 17 beside the status of each candidate
        Q = pd.read_csv(qrp_path)
        FT_ = pd.read_csv(os.path.join(RES, QRP_FAMILY_FILE))
        assert hashlib.md5(open(os.path.join(RES, QRP_FAMILY_FILE), 'rb').read()).hexdigest() == QRP_FAMILY_MD5
        fam = FT_[(FT_.reading == 'B primary') & (FT_.weighting == 'equal weight per cell')].iloc[0]
        famx = FT_[(FT_.reading == 'B primary') & (FT_.weighting != 'equal weight per cell')].iloc[0]
        rows17 = []
        for k, c in enumerate(CAND.itertuples(), start=1):
            q = Q[Q.cell_key == c.cell_key]
            assert len(q) and int(q.no.iloc[0]) == k, (c.cell_key, k)
            pr = q[q.role == 'primary'].iloc[0]
            oth = q[q.role != 'primary']
            fb = str(pr.family).startswith('B')
            rows17.append(dict(no=k, cell_key=c.cell_key, label_class=c.label_class, family=pr.family, primary_reading=pr.reading, draw_set=pr.draw_set,
                               n_draws=int(pr.n_draws), mean_difference=pr.mean_difference, stored_lead=pr.stored_lead, share_of_stored_lead=pr.share_of_stored_lead,
                               p_two_sided=pr.p_two_sided, family_size=int(pr.family_size), p_holm_two_sided=pr.p_holm_two_sided,
                               standing_two_sided_holm=pr.standing_two_sided_holm, verdict_of_run_17=pr.verdict, word_of_run_17=pr.word,
                               family_statement_of_run_17=(f"{fam.statement} (mean share {fam.mean_share_of_stored_lead:.3f}, one-sided p {fam.p_one_sided:.4f}, "
                                                           f"{int(fam.draws)} draws; one entry per arm, label and encoder: {famx.statement})") if fb else '',
                               other_readings='; '.join(f'{o.reading}: {o.standing_two_sided_holm}' for o in oth.itertuples()),
                               replication_status=c.replication_status, related_on_new_data=c.related_on_new_data))
        pd.DataFrame(rows17).to_csv(os.path.join(HERE, 'lca_run17_readings.csv'), index=False)
    SETT = lead_settings(ST)
    SETT.to_csv(os.path.join(HERE, 'lca_lead_settings.csv'), index=False)
    ST2 = lead_status(L2, FACTS)
    REL2, RST2 = related_readings(L2, ST2, UNITS)
    ST2 = ST2.merge(RST2, on='cell_key', how='left', validate='one_to_one')
    ST2.drop(columns='main_row').to_csv(os.path.join(D2, 'lca_lead_status.csv'), index=False)
    lead_settings(ST2).to_csv(os.path.join(D2, 'lca_lead_settings.csv'), index=False)
    BAL = balance(L1, LM)
    BAL.to_csv(os.path.join(HERE, 'lca_real_strong_balance.csv'), index=False)
    balance(L2, LM[LM.reading_class != 'repeat reading']).to_csv(os.path.join(D2, 'lca_real_strong_balance.csv'), index=False)
    second_path = os.path.join(HERE, 'lca_second_reading.json')
    SEC = second_reading(ST, json.load(open(second_path, encoding='utf-8'))['readings']) if os.path.exists(second_path) else pd.DataFrame()
    if len(SEC):
        SEC.to_csv(os.path.join(HERE, 'lca_second_reading.csv'), index=False)
    par = list(PAR) + paragraph(VSX[VERSION_NAMES[0]], S_STORED + ', exact relation for the one-sided p', 'V1')
    for scope, x in [(S_ALL, d), (S_FIRST, first), (S_MEANS, dm), (S_MEANS2, dm_first)]:
        for name, v in list(versions(x).items())[:3]:
            par += paragraph(v, scope, name.split(' ')[0])
    PARA = pd.DataFrame(par)
    PARA.to_csv(os.path.join(HERE, 'lca_paragraph.csv'), index=False)
    # leads of the status table whose pair of models has no entry in the pair facts (the list of pairs came from the leads of stage 2)
    lead_sel = L1[(L1.ahead_h == 1) & L1.comparator_class.isin(STRONG) & L1.label_class.isin(['real', 'public']) & (L1.mis_scaled_kernel == 0)]
    nf = lead_sel[[k not in FACTS for k in zip(lead_sel.source_file, lead_sel.quantum_arm, lead_sel.comparator)]]
    nf.groupby(['source_file', 'quantum_arm', 'comparator'], sort=False).agg(rows_ahead=('cell', 'size'), cells=('cell_key', 'nunique')).reset_index().to_csv(
        os.path.join(HERE, 'lca_lead_pairs_without_facts.csv'), index=False)
    # the means-only rows and the rows set aside
    mo = LM
    MO = pd.DataFrame([dict(label_class=lc, comparator_class=cc, **LC.count(g)) for (lc, cc), g in mo.groupby(['label_class', 'comparator_class'], sort=True)]
                      + [dict(label_class='all', comparator_class='all', **LC.count(mo))])
    MO.to_csv(os.path.join(HERE, 'lca_census_means_only.csv'), index=False)
    aside = NOT[NOT.not_counted_reason.str.startswith('set aside')]
    AS = aside.groupby(['not_counted_reason', 'reader', 'source_file'], sort=False).size().reset_index(name='rows')
    AS.to_csv(os.path.join(HERE, 'lca_set_aside.csv'), index=False)

    # ---- amendment 7, point 1: how often the selected or weighted kernel of an arm is a quantum one
    sel_rows = []
    for blockname, x in [('paired contrasts', L1), ('pairings stored as means only', LM)]:
        s = x[x.selection_status != '']
        for (folder, arm, kind, status), g in s.groupby(['source_folder', 'quantum_arm', 'selection_rule_kind', 'selection_status'], sort=True):
            fits, withq = int(g.selection_fits.sum()), int(g.selection_fits_with_a_quantum_member.sum())
            sel_rows.append(dict(block=blockname, source_folder=folder, quantum_arm=arm, rule_kind=kind, selection_status=status, rows=len(g), cells=g.cell_key.nunique(),
                                 fits_behind_the_rows=fits, of_these_with_a_quantum_member=withq, share_with_a_quantum_member=(round(withq / fits, 4) if fits else ''),
                                 ahead_on_mean=int((g.delta_quantum_minus_comparator > 0).sum()), behind_on_mean=int((g.delta_quantum_minus_comparator < 0).sum()),
                                 ahead_after_holm=int(g.ahead_h.sum()), behind_after_holm=int(g.behind_h.sum())))
    SELT = pd.DataFrame(sel_rows)
    SELT.to_csv(os.path.join(HERE, 'lca_selection_by_arm.csv'), index=False)
    sel_aside = NOT[NOT.not_counted_reason.str.contains('classical in every fit|no quantum member has a stored weight in any fit')]

    # ---- repeat readings beside the first reading of their cell
    stat = lambda x: np.where(x.ahead_h == 1, 'ahead after Holm', np.where(x.behind_h == 1, 'behind after Holm', np.where(x.p_two_sided.isna(), 'no p stored', 'neither')))
    L1['status'] = stat(L1)
    fr = L1[L1.reading_class != 'repeat reading'].drop_duplicates('cell_key').set_index('cell_key')
    rep = L1[L1.reading_class == 'repeat reading']
    assert rep.cell_key.isin(fr.index).all()
    f = fr.loc[rep.cell_key]
    REP = pd.DataFrame({'cell_key': rep.cell_key.to_numpy(), 'first_source_file': f.source_file.to_numpy(), 'first_protocol': f.protocol.to_numpy(),
                        'first_census_stage': f.census_stage.to_numpy(), 'first_delta': f.delta_quantum_minus_comparator.to_numpy(),
                        'first_p_holm': f.p_holm_v.to_numpy(), 'first_status': f.status.to_numpy(), 'source_file': rep.source_file.to_numpy(),
                        'protocol': rep.protocol.to_numpy(), 'reading_kind': rep.reading_kind.to_numpy(), 'quantum_arm': rep.quantum_arm.to_numpy(),
                        'comparator': rep.comparator.to_numpy(), 'n_seeds': rep.n_seeds.to_numpy(), 'delta': rep.delta_quantum_minus_comparator.to_numpy(),
                        'p_holm': rep.p_holm_v.to_numpy(), 'status': rep.status.to_numpy()})
    REP['same_sign_as_first'] = (np.sign(REP.delta) == np.sign(REP.first_delta)).astype(int)
    REP.to_csv(os.path.join(HERE, 'lca_repeat_readings.csv'), index=False)
    opp = ((REP.first_status == 'ahead after Holm') & (REP.status == 'behind after Holm')) | ((REP.first_status == 'behind after Holm') & (REP.status == 'ahead after Holm'))
    RS = REP.assign(opposite=opp.astype(int)).groupby(['source_file', 'reading_kind'], sort=False).agg(
        repeat_readings=('delta', 'size'), cells=('cell_key', 'nunique'), same_sign_as_first=('same_sign_as_first', 'sum'),
        first_ahead_after_holm=('first_status', lambda s: int((s == 'ahead after Holm').sum())), ahead_after_holm=('status', lambda s: int((s == 'ahead after Holm').sum())),
        first_behind_after_holm=('first_status', lambda s: int((s == 'behind after Holm').sum())), behind_after_holm=('status', lambda s: int((s == 'behind after Holm').sum())),
        opposite_settled_status=('opposite', 'sum')).reset_index()
    RS.to_csv(os.path.join(HERE, 'lca_repeat_summary.csv'), index=False)
    REP[opp].to_csv(os.path.join(HERE, 'lca_repeat_opposite.csv'), index=False)

    # ---- the rule for a complemented one-sided p (amendments 4 and 5): the exact relation (used), the stored expression, the letter of amendment 3
    RULES = ['exact relation: 2 x (1 - p + step of the test) (used by the complete version)',
             'stored expression: 2 x (1 - p), and 1 when the stored p is 1 (b01b_cells.csv: always 1)', 'letter of amendment 3: 2 x (1 - p)']

    def behind_counts(frame, rule):
        x = frame.copy()
        m = x.one_sided_p_against.notna()
        po = x.one_sided_p_against[m]
        if rule == RULES[1]:
            x['p_two_sided'] = x.p_two_sided_stored_expression
        elif rule == RULES[2]:
            x.loc[m, 'p_two_sided'] = np.minimum(1.0, 2 * (1 - po))
        v = LC.with_holm(x)
        cnt = LC.count(v)
        mm = v[v.one_sided_p_against.notna()]
        return dict(rule=rule, rows_with_a_complemented_p=int(m.sum()), of_these_with_stored_p_equal_to_1=int((po == 1).sum()),
                    behind_raw_p_lt_0_05=cnt['behind_raw_p_lt_0_05'], behind_after_holm=cnt['behind_after_holm'],
                    ahead_after_holm=cnt['ahead_after_holm'],
                    behind_after_holm_among_these_rows=int(((mm.delta_quantum_minus_comparator < 0) & (mm.p_holm_v < ALPHA)).sum()))
    sens = []
    for scope, x in [(S_STORED, d[~is_new]), (S_ALL, d), (S_FIRST, first)]:
        for rule in RULES:
            sens.append(dict(scope=scope, **behind_counts(x, rule)))
    SENS = pd.DataFrame(sens)
    SENS.to_csv(os.path.join(HERE, 'lca_one_sided_sensitivity.csv'), index=False)
    got = SENS[(SENS.scope == S_STORED) & (SENS.rule == RULES[1])].iloc[0]
    assert int(got.behind_after_holm) == 351 and int(got.ahead_after_holm) == 462, 'the stored expression does not give the stored counts'

    # ---- identical re-tabulations inside the stored 24 files (reported, the stored counts are not changed)
    s = d[~is_new & d.delta_quantum_minus_comparator.notna() & (d.delta_quantum_minus_comparator != 0)].copy()
    s['_d'], s['_p'] = s.delta_quantum_minus_comparator.round(9), s.p_two_sided.round(9).fillna(-1)
    s['_enc'] = s.encoder.fillna('')
    keyc = ['data_or_label', '_enc', 'metric', 'n_seeds', '_d', '_p']
    grp = s.groupby(keyc)
    sizes = grp.source_file.transform('size')
    twins = s[sizes > 1].copy()
    twins['group'] = twins.groupby(keyc).ngroup()
    twins['files_in_group'] = twins.groupby('group').source_file.transform('nunique')
    twins['same_cell_in_group'] = twins.groupby('group').cell.transform('nunique').eq(1).astype(int)
    twins[['group', 'files_in_group', 'same_cell_in_group', 'source_file', 'protocol', 'data_or_label', 'encoder', 'cell', 'quantum_arm', 'comparator', 'metric',
           'n_seeds']].sort_values('group').to_csv(os.path.join(HERE, 'lca_stored_identical_rows.csv'), index=False)
    n_groups, n_rows_extra = int(twins.group.nunique()), int(len(twins) - twins.group.nunique())

    # ---- duplicate checks of copy tables that have no reader (amendment 3, point 4)
    doc = json.load(open(os.path.join(HERE, 'lca_readers_stage2.json'), encoding='utf-8'))

    def as_text(v):
        if isinstance(v, (int, np.integer)):
            return str(int(v))
        if isinstance(v, (float, np.floating)):
            return '' if np.isnan(v) else (str(int(v)) if float(v).is_integer() else repr(float(v)))
        return str(v)

    def keep(t, conds):
        m = pd.Series(True, index=t.index)
        for c in conds or []:
            vals = [as_text(v) for v in (c[2] if isinstance(c[2], list) else [c[2]])]
            col = t[c[0]].map(as_text)
            m &= col.isin(vals) if c[1] == 'in' else ~col.isin(vals)
        return t[m]

    def sig(x, digits):
        return float(f'{x:.{digits - 1}e}') if digits and np.isfinite(x) else x

    LATER_DOCS = [json.load(open(os.path.join(HERE, f), encoding='utf-8')) for f in sorted(os.listdir(HERE))
                  if f.startswith('lca_readers_stage') and f.endswith('.json') and f not in ('lca_readers_stage2.json', 'lca_readers_stage2b.json')]
    DC = []
    for c in doc['duplicate_checks'] + [x for dl in LATER_DOCS for x in dl.get('duplicate_checks', [])]:
        copy = keep(pd.read_csv(os.path.join(RES, c['file']), low_memory=False), c.get('where'))
        orig = keep(pd.read_csv(os.path.join(RES, c['original_file']), low_memory=False), c.get('original_where'))
        index = {}
        for r in orig.to_dict('records'):
            index.setdefault(tuple(as_text(r[k[1]]) for k in c['keys']), []).append(float(r[c['original_delta']]))
        exact = rounded = found = 0
        for r in copy.to_dict('records'):
            key = tuple((k[2].get(as_text(r[k[0]]), as_text(r[k[0]])) if len(k) > 2 else as_text(r[k[0]])) for k in c['keys'])
            cands = index.get(key, [])
            found += bool(cands)
            v = float(r[c['delta']]) * c.get('sign', 1)
            exact += any(abs(v - o) <= 1e-9 for o in cands)
            rounded += any(abs(v - o) <= 1e-9 or sig(v, c.get('rounding')) == sig(o, c.get('rounding')) for o in cands)
        DC.append(dict(id=c['id'], source_folder=c['file'].split('/')[0], copy_table=c['file'], original_table=c['original_file'], rows=len(copy),
                       rows_with_counterpart=found, identical_to_1e_9=exact, identical_within_rounding=rounded,
                       significant_digits_of_the_copy=c.get('rounding') or '', expected_by_the_auditor=c.get('identical_expected', ''),
                       all_rows_are_copies=int(rounded == len(copy)), note=c.get('note', '')))
    DC = pd.DataFrame(DC)
    DC.to_csv(os.path.join(HERE, 'lca_duplicate_checks.csv'), index=False)

    # ---- the folder table (amendment 3, point 2) and the models table (point 7)
    classes = json.load(open(os.path.join(HERE, 'lca_folder_classes.json'), encoding='utf-8'))
    SO = pd.read_csv(os.path.join(HERE, 'lca_sources.csv'))
    SO['folder'] = SO.source_file.str.split('/').str[0]
    FT = []
    for folder, info in classes['folders'].items():
        x = SO[SO.folder == folder]
        chk = DC[DC.source_folder == folder]
        new_x = x[x.census_version != V_STORED]
        FT.append(dict(folder=folder, first_commit=info.get('first_commit', ''), first_table_commit=info.get('first_table_commit', ''), **{'class': info['class']},
                       files_read=x.source_file.nunique(), files_read_by_the_stored_census=x.source_file[x.census_version == V_STORED].nunique(),
                       rows_of_the_stored_census=int(x.rows_read[x.census_version == V_STORED].sum()), rows_read_now=int(new_x.rows_read.sum()),
                       rows_added=int(new_x.counted.sum()), of_these_means_only=int(new_x.means_only_counted.sum()), duplicates=int(new_x.duplicates.sum()),
                       pooled_copies=int(new_x.pooled_copies.sum()), set_aside=int(new_x.set_aside.sum()),
                       class_now=((info['class'] + ', now read as means only (amendment 5)') if info['class'] == 'v' and int(new_x.means_only_counted.sum())
                                  else 'vi, released and read in ' + info.get('released', 'stage 3 (amendment 8)') if info['class'] == 'vi' and int(new_x.rows_read.sum()) else info['class']),
                       copy_tables_checked=len(chk), copy_rows=int(chk.rows.sum()) if len(chk) else 0,
                       copy_rows_identical=int(chk.identical_within_rounding.sum()) if len(chk) else 0, reason=info['reason']))
    FT = pd.DataFrame(FT)
    FT.to_csv(os.path.join(HERE, 'lca_folders.csv'), index=False)
    M = []
    doc2b = json.load(open(os.path.join(HERE, 'lca_readers_stage2b.json'), encoding='utf-8'))
    for r in doc['readers'] + doc2b['readers'] + [x for dl in LATER_DOCS for x in dl['readers']]:
        for name, m in r['models'].items():
            M.append(dict(reader=r['id'], source_file=r['file'], model=name, side='quantum' if m['side'] == 'q' else 'classical', role=m.get('role', ''),
                          comparator_class=m.get('class', ''), kernel_kind=m.get('kind', ''), class_weighted=m.get('weighted', ''), tuned=m.get('tuned', ''),
                          mis_scaled_kernel=m.get('mis_scaled', ''), product_circuit=m.get('product_circuit', ''), evidence=m.get('evidence', '')))
    M += [dict(reader='stage 1', source_file=k, model=m['model'], side=m['side'], role=m['model'], comparator_class='', kernel_kind='', class_weighted=m['weighted'],
               tuned=m.get('tuned', ''), mis_scaled_kernel=0, evidence=m['evidence']) for k, ms in doc['stage1'].get('models', {}).items() for m in ms]
    pd.DataFrame(M).to_csv(os.path.join(HERE, 'lca_models.csv'), index=False)

    # ---- summary
    cols = ['contrasts', 'families', 'contrasts_with_p', 'ahead_on_mean', 'behind_on_mean', 'equal_on_mean', 'ahead_raw_p_lt_0_05', 'behind_raw_p_lt_0_05',
            'ahead_after_holm', 'behind_after_holm', 'ahead_after_holm_and_stored_holm', 'interval_above_0_no_p', 'interval_below_0_no_p']

    def md(df, first_cols, cc=cols):
        L = ['| ' + ' | '.join(first_cols + cc) + ' |', '|' + '---|' * (len(first_cols) + len(cc))]
        for r in df.to_dict('records'):
            L.append('| ' + ' | '.join(str(r[c]) for c in first_cols + cc) + ' |')
        return L
    L = ['# Census of stored contrasts, complete version, stage 4, final (generated by lca_census.py)', '',
         f'Input: lca_advantages_cells.csv.gz (md5 of its content {md5_text}). Headline: the block of paired contrasts, {len(d)} rows: {int((~is_new).sum())} stored on '
         f'11 Nov 2026 and {int(is_new.sum())} added ({int((nw.census_stage == "stage 1").sum())} in stage 1, {int((nw.census_stage == "stage 2").sum())} in stage 2). '
         f'Beside it, never added into the headline: {len(dm)} pairings stored as means only ({len(dm_first)} on cells that no paired row reads); '
         f'{len(NOT)} rows read and not counted ({int(NOT.not_counted_reason.str.startswith("duplicate").sum())} duplicates, '
         f'{int(NOT.not_counted_reason.str.startswith("pooled").sum())} pooled copies, {len(aside)} set aside). '
         f'Families of new files that hold first and repeat readings: {n_split}. The complete version counts with the exact relation for a '
         f'complemented one-sided p ({n_changed} rows get another p than under the stored expression).', '',
         f'Stored census reproduced on the stored rows: {int(CK.agree.sum())} of {len(CK)} checks agree.', '',
         f'Identical rows inside the stored table: {n_groups} groups, {n_rows_extra} rows beyond the first of their group (lca_stored_identical_rows.csv).', '',
         '## Totals', ''] + md(SC, ['scope', 'version'])
    L += ['', '## Count 1 by comparator class', ''] + md(CLS1, ['version', 'comparator_class'])
    L += ['', '## Count 1, subsets', ''] + md(SUB1[SUB1.version == VERSION_NAMES[0]], ['subset'])
    L += ['', '## Count 1, full-size experiments on MIMIC-CXR', ''] + md(FULL1[FULL1.version.isin(VERSION_NAMES[:2])], ['version', 'experiment'])
    L += ['', '## Leads on real and public labels against tuned, matched or best comparators, by setting (lca_lead_settings.csv)', '',
          '| ' + ' | '.join(SETT.columns) + ' |', '|' + '---|' * len(SETT.columns)]
    L += ['| ' + ' | '.join(str(v) for v in r) + ' |' for r in SETT.itertuples(index=False)]
    L += ['', '## Replication status of the lead cells (lca_lead_status.csv, lca_lead_related.csv)', '',
          '; '.join(f'{k}: {int(v)}' for k, v in ST.replication_status.value_counts().items()) + '. Candidates (ahead of the strongest tuned, matched or best comparator of '
          f'the same cell): {len(CAND)}: ' + '; '.join(f'{k}: {int(v)}' for k, v in CAND.replication_status.value_counts().items()) + '.']
    L += ['', '## New rows by source file and reading class', ''] + md(SRCT, ['census_stage', 'commit_group', 'source_file', 'reading_class', 'label_kind'])
    L += ['', '## What the stored version left out', '', '| ' + ' | '.join(pd.DataFrame(left).columns) + ' |', '|' + '---|' * len(pd.DataFrame(left).columns)]
    L += ['| ' + ' | '.join(str(v) for v in r.values()) + ' |' for r in left]
    L.append('')
    open(os.path.join(HERE, 'lca_summary.md'), 'w').write('\n'.join(L))
    t1, t2 = TOT1.iloc[0], TOT2.iloc[0]
    print(f'count 1: {t1.contrasts} contrasts in {t1.families} families, ahead after Holm {t1.ahead_after_holm}, behind {t1.behind_after_holm}; '
          f'count 2: {t2.contrasts} in {t2.families}, ahead {t2.ahead_after_holm}, behind {t2.behind_after_holm}')
    print(f'cells with a lead (count 1): {len(BC)}; duplicate checks: {int(DC.all_rows_are_copies.sum())} of {len(DC)} copy tables identical in every row')
    print(f'status table: {len(ST)} cells ({ST.label_class.value_counts().to_dict()}), {len(SETT)} settings; lead pairs without facts: {len(nf)} rows; '
          f'means-only pairings {len(dm)} ({len(dm_first)} on cells no paired row reads); set aside {len(aside)}; rows whose p changes under the exact relation {n_changed}')
    # ---- decision of the owner of 21 Nov 2026 on stage 3b, point 3 (a sensitivity; no rule and no count of the census uses it): the headline without the rows
    # that are counted only because a stored pick differs while every stored test score of every fit is equal (lca_repeat_equal_scores_pairs.csv)
    EQP = pd.read_csv(os.path.join(HERE, 'lca_repeat_equal_scores_pairs.csv'), keep_default_na=False, dtype=str)
    idc = ['reader', 'source_file', 'protocol', 'data_or_label', 'encoder', 'cell', 'quantum_arm', 'comparator', 'metric']
    later = set(map(tuple, EQP[idc].to_numpy()))
    ident = lambda x: [tuple(t) for t in x[idc].astype(str).to_numpy()]
    m1 = np.array([k in later for k in ident(d)], dtype=bool)
    m2 = np.array([k in later for k in ident(first)], dtype=bool)
    dropped = d[m1]
    assert len(dropped) and not (dropped.reading_class == 'first reading').any(), 'a row of the sensitivity is the first reading of its cell'
    sens = []
    for scope, x, mask in [(S_ALL, d, m1), (S_FIRST, first, m2)]:
        for what, frame in [('as counted', x), ('without the rows counted only because a stored pick differs while every stored test score is equal', x[~mask])]:
            c = cell_count(versions(frame)[VERSION_NAMES[0]])
            sens.append(dict(scope=scope, version=VERSION_NAMES[0], rows=what, rows_left_out=int(len(x) - len(frame)),
                             **{k: c[k] for k in ['contrasts', 'families', 'cells', 'ahead_on_mean', 'behind_on_mean', 'ahead_after_holm', 'cells_ahead_after_holm',
                                                  'behind_after_holm', 'cells_behind_after_holm']}))
    pd.DataFrame(sens).to_csv(os.path.join(HERE, 'lca_sensitivity_equal_scores.csv'), index=False)
    dq_, ph_ = dropped.delta_quantum_minus_comparator, dropped.p_holm_family
    dropped = dropped.assign(_a=((dq_ > 0) & (ph_ < ALPHA)).astype(int), _b=((dq_ < 0) & (ph_ < ALPHA)).astype(int), _lead=dropped.cell_key.isin(set(ST.cell_key)).astype(int))
    dropped.groupby(['label_class', 'source_file', 'data_or_label', 'comparator', 'comparator_class', 'metric'], sort=True).agg(
        rows=('cell', 'size'), ahead_after_holm_as_counted=('_a', 'sum'), behind_after_holm_as_counted=('_b', 'sum'),
        rows_on_a_lead_cell_of_the_status_table=('_lead', 'sum')).reset_index().to_csv(os.path.join(HERE, 'lca_sensitivity_equal_scores_rows.csv'), index=False)
    print(f'sensitivity: {len(EQP)} pairs with another stored pick and equal test scores, {len(later)} later rows, {int(m1.sum())} of them counted in count 1 and {int(m2.sum())} in count 2')
    print(f'selection: set aside {len(sel_aside)}; paired rows by status {d.selection_status[d.selection_status != ""].value_counts().to_dict()}; class changes: {len(CHG)} lines; '
          f'lead cells by selection flag {ST.selection_flag.replace("", "none").str.replace(r" in .*", "", regex=True).value_counts().to_dict()}')
    print(f'related readings {len(REL)}; replication status {ST.replication_status.value_counts().to_dict()}; candidates {len(CAND)}: '
          f'{CAND.replication_status.value_counts().to_dict()}; second reading rows {len(SEC)}')
    print('lca_census finished')


TIMES_GROUP = {}
if __name__ == '__main__':
    _doc = json.load(open(os.path.join(HERE, 'lca_readers_stage2.json'), encoding='utf-8'))
    T0 = 1794436528
    _times = dict(_doc['first_commit_unix'], **json.load(open(os.path.join(HERE, 'lca_readers_stage2b.json'), encoding='utf-8'))['first_commit_unix'])
    for _f in sorted(os.listdir(HERE)):
        if _f.startswith('lca_readers_stage') and _f.endswith('.json') and _f not in ('lca_readers_stage2.json', 'lca_readers_stage2b.json'):
            _times.update(json.load(open(os.path.join(HERE, _f), encoding='utf-8'))['first_commit_unix'])
    TIMES_GROUP = {f: ('A' if t < T0 - 3600 else 'B' if t <= T0 else 'C') for f, t in _times.items()}
    main()
