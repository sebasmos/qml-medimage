#!/usr/bin/env python
"""lca_advantages.py: the table of stored contrasts of 11 Nov 2026, rebuilt from its 24 source files and
extended with the result folders added since (RUNBOOK.md of this folder, sections 2 to 5, amendment 1).

  python -B results/2026-11_lead_census_all_runs/lca_advantages.py

Reads tracked aggregate CSV files only (no per-row file, no refit, seconds on a login node) and writes, in
this folder only: lca_rebuild_check.csv, lca_sources.csv, lca_advantages_cells.csv.

Stored readers: results/2026-11_favourable_regime/fv_advantages.py is a flat script that writes its outputs
when it runs, so it is not imported. Its text (md5 pinned) is read, cut before its first write statement and
executed unchanged: the 24 reader blocks, the function add() and the family columns are the stored code.
Step 1 asserts that this rebuilds the stored advantages_cells.csv byte for byte and row for row. Step 2 adds
one reader per new source file through the stored add(). Step 3 computes the family columns of the extended
table with the stored statements and asserts that the stored rows did not move.
"""
import gzip
import hashlib
import io
import json
import os
import re
import sys

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
STORED_SCRIPT = os.path.join(RES, '2026-11_favourable_regime', 'fv_advantages.py')
STORED_SCRIPT_MD5 = '0b621adf087b29984af10d2dc86fc342'
STORED_CELLS = os.path.join(RES, '2026-11_favourable_regime', 'advantages_cells.csv')
STORED_CELLS_MD5 = '8f7e3657b4139067cee6ef90819b7cc4'
WRITE_LINE = "df.to_csv(os.path.join(HERE, 'advantages_cells.csv'), index=False)"
FRAME_LINE = 'df = pd.DataFrame(ROWS)'
V_STORED, V_NEW = '2026-11-11', '2026-11-21'
N_STORED, N_STORED_FAMILIES, N_STAGE1 = 10049, 422, 20256
T_STORED = 1794436528                                   # 11 Nov 2026, 17:35:28 EST: the stored table was written
SPEC_FILE_MD5 = 'ed624c41f534d70281d7c44a1325f055'                               # md5 of lca_readers_stage2.json as committed with amendment 3
SPEC2B_FILE_MD5 = '8128cfee1faadf3fc06f63c4193deb5a'                             # md5 of lca_readers_stage2b.json as committed with amendment 5
SELECTION_FACTS_MD5 = 'd02e5466b0c76f523b4a33284460cae9'                                     # md5 of lca_selection_facts.csv as committed with amendment 7
CLASSES_MD5 = '439a56076918a7d9d5d45600d697e4cd'                                               # md5 of lca_comparator_classes.json as committed with amendment 9
# amendment 9, point 1: picks and weights read from the stored part files by another folder (a source of facts, not of contrasts)
PICKS_FILE = os.path.join(RES, '2026-11_hybrid_selection_picks', 'picks_by_row_all.csv')
PICKS_MD5 = '088492fe62e7996dad745cdfd927e2a8'
REPEAT_FACTS_MD5 = '5b97f303bf33e491d4973af4f7b3d785'                                                                    # md5 of lca_repeat_facts.csv as committed with amendment 9

NEW_MD5 = {   # from the checksums.md5 of each source folder
    '2026-11_scale_v3_seeds10to19/paired_tests_s10to19.csv': '04b30fdb8e3e1472c0307c9975c223c2',
    '2026-11_scale_v3_seeds10to19/paired_tests_s0to19.csv': 'bb13503d1ee4f44d284faaccf1382b74',
    '2026-11_scale_v3_widegrid/paired_tests_wide.csv': '56a2d2b24bfd9fdbc3ba2cb8b7235b34',
    '2026-11_scale_v3_cpu_check/paired_tests_haswell_A.csv': '88728568664ea78be66ae2449bd1535f',
    '2026-11_scale_v3_cpu_check/paired_tests_haswell_B.csv': '35094b1db41df27cec9810956ab650f9',
    '2026-11_scale_v3_cpu_check/paired_tests_haswell_C.csv': '8204e74556a9ea0e821d05e5cb0ef446',
    '2026-11_scale_v3_cpu_check/paired_tests_cooperlake_A.csv': '27b14c312b235600fc278b04c28fba38',
    '2026-11_scale_v3_cpu_check/paired_tests_cooperlake_B.csv': '35534f8ee0ad97a292189cfdf6c21e71',
    '2026-11_scale_v3_cpu_check/paired_tests_cooperlake_C.csv': 'b74d0dd38c30bb44319b03e6326cce66',
    '2026-11_scale_v3_cpu_check/paired_tests_skylakex_A.csv': '1c07f71136671e6b96b57a491853e64a',
    '2026-11_scale_v3_cpu_check/paired_tests_skylakex_B.csv': '1ff928bf34fc1d83cb678f52f7dbb091',
    '2026-11_scale_v3_cpu_check/paired_tests_skylakex_C.csv': '562c4b00c048979d578d4fc192b277d3',
    '2026-11_two_repetition_finding_labels/cells.csv': 'a1d2cd2b5e2da51252958ef584196b57',
    '2026-11_two_repetition_finding_labels/holdout_cells.csv': 'e390139e490b893749df3cfa1017c633',
    '2026-11_two_repetition_finding_labels/pooled20_cells.csv': 'f2c677305fe05c96ce494b8224b9aa5d',
    '2026-11_bands_two_repetition_widegrid/stored_families_cells.csv': '5cf637c129d31422f34eccc702f46a2e',
    '2026-11_bands_two_repetition_widegrid/cells.csv': 'ff8a36dee170e620bcfd3aefaf1b527b',
    '2026-11_favourable_regime_svm_converged/contrasts.csv': '90187bbf8fd5a4330c3845416745e428',
    '2026-11_favourable_regime_svm_converged/combined_contrasts.csv': 'cfa0b7d2fb7c714f0e2caa12cbd3c1b0',
    '2026-11_favourable_regime_comparators_mlp_ext/lead_widest_stage.csv': 'b98a2f14491cd6765e83cfffa4d45526',
    '2026-11_finite_shot_large_q/contrasts.csv': 'c2972a3131c1a4306f24934888273717',
    '2026-11_noise_v3_all_rows/contrasts.csv': '52105b9dc4c52a39056c0a72af6ec6d7',
    '2026-11_echo_new_splits/tasks_by_split.csv': '97d3ee868da7af2e6c2908ed5443fd95',
}

UNTUNED, TUNED, BEST = 'untuned', 'tuned or matched classical', 'best tuned classical set'

# reading kinds (RUNBOOK amendment 1, point 4)
K_FIRST = 'first seed set of the run'
K_SEEDS = 'other seeds or splits'
K_POOLED = 'pooled seeds (overlaps a reading already counted)'
K_GRID = 'wider or other tuning grid, or refit, of the same units'
K_AGAIN = 'stored grids computed again'
K_HARD = 'other hardware'
K_AFTER = 'sensitivity added after the results were seen'
K_SELECT = 'sensitivity selection of the same fits'
K_REF = 'reference or restated rows of an earlier run'
K_SET = 'larger candidate set of the best classical model'
K_CAND = 'other candidate set of the best classical model'      # amendment 2
BEST_ROLE = 'best classical model'                                  # one role for every candidate set (section 4; amendment 2)


def md5_file(path):
    return hashlib.md5(open(path, 'rb').read()).hexdigest()


# ------------------------------------------------------------------ step 1: the stored readers, unchanged
raw = open(STORED_SCRIPT, 'rb').read()
assert hashlib.md5(raw).hexdigest() == STORED_SCRIPT_MD5, 'the stored script changed'
text = raw.decode('utf-8')
assert text.count(WRITE_LINE) == 1 and text.count(FRAME_LINE) == 1
i_frame, i_write = text.index(FRAME_LINE), text.index(WRITE_LINE)
assert i_frame < i_write
READERS, FAMILY = text[:i_frame], text[i_frame:i_write]
for token in ('to_csv', 'open(', '.write(', 'to_json', 'savetxt', 'os.remove', 'os.rename', 'makedirs', 'shutil'):
    assert token not in READERS + FAMILY, f'the executed stored text would write: {token}'
ns = {'__file__': STORED_SCRIPT, '__name__': 'fv_advantages_stored_text'}
exec(compile(READERS, STORED_SCRIPT, 'exec'), ns)
assert not ns['NOTES'], f'stored source files missing: {ns["NOTES"]}'
n_stored = len(ns['ROWS'])
FAMILY_CODE = compile('\n' * READERS.count('\n') + FAMILY, STORED_SCRIPT, 'exec')
exec(FAMILY_CODE, ns)
rebuilt = ns['df'].copy()
FAM = list(ns['fam'])

stored_bytes = open(STORED_CELLS, 'rb').read()
assert hashlib.md5(stored_bytes).hexdigest() == STORED_CELLS_MD5, 'the stored table changed'
rebuilt_bytes = rebuilt.to_csv(index=False).encode('utf-8')
a = pd.read_csv(io.BytesIO(stored_bytes))
b = pd.read_csv(io.BytesIO(rebuilt_bytes))
same_shape = a.shape == b.shape and list(a.columns) == list(b.columns)
rows_equal = False
n_rows_differ = np.nan
if same_shape:
    eq = ((a == b) | (a.isna() & b.isna())).all(axis=1)
    n_rows_differ = int((~eq).sum())
    rows_equal = n_rows_differ == 0
CHECK = [
    ('rows rebuilt from the 24 source files', len(rebuilt), N_STORED),
    ('families rebuilt', rebuilt.groupby(FAM).ngroups, N_STORED_FAMILIES),
    ('source files read', rebuilt.source_file.nunique(), 24),
    ('rows of the stored advantages_cells.csv', len(a), N_STORED),
    ('same columns in the same order as the stored table', int(same_shape), 1),
    ('rows that differ from the stored table (every column, read back from CSV)', n_rows_differ, 0),
    ('md5 of the rebuilt CSV text equals the md5 of the stored file', int(hashlib.md5(rebuilt_bytes).hexdigest() == STORED_CELLS_MD5), 1),
]
CK = pd.DataFrame(CHECK, columns=['check', 'value', 'expected'])
CK['agree'] = [int(v == e) for v, e in zip(CK.value, CK.expected)]
CK.to_csv(os.path.join(HERE, 'lca_rebuild_check.csv'), index=False)
print(CK.to_string(index=False))
if not (rows_equal and CK.agree.all()):
    sys.exit('STOP: the stored table is not reproduced from its 24 sources; no new row is added (see lca_rebuild_check.csv)')

# stored rows whose two-sided p is the complement of a stored one-sided p: the one-sided p is read again from the two files
STORED_AGAINST = [np.nan] * n_stored
MC_DRAWS = {'2026-11_method_hybrid_kernels_pqk/b01b_cells.csv': 200000}   # aggregate_b01b.py signflip(): p = (1 + count) / (1 + draws)
for name, rule in [('b02_contrasts.csv', 'b02'), ('b01b_cells.csv', 'b01b')]:
    sf = '2026-11_method_hybrid_kernels_pqk/' + name
    t = ns['rd'](sf)
    t = t[[ns['is_q'](x) and not ns['is_q'](y) for x, y in zip(t.a, t.b)]]
    idx = [i for i, r in enumerate(ns['ROWS']) if r['source_file'] == sf]
    assert len(idx) == len(t), sf
    for i, (m, pb) in zip(idx, zip(t['mean'], t.p_better)):
        assert abs(ns['ROWS'][i]['delta_quantum_minus_comparator'] - m) < 1e-15
        if not m > 0:
            STORED_AGAINST[i] = float(pb)
            expect = (min(1.0, 2 * (1 - pb)) if pb < 1 else 1.0) if rule == 'b02' else 1.0
            assert abs(ns['ROWS'][i]['p_two_sided'] - expect) < 1e-15, (sf, i)

# ------------------------------------------------------------------ step 2: one reader per new source file
add, rd, TWO, ONE, cclass = ns['add'], ns['rd'], ns['TWO'], ns['ONE'], ns['comparator_class']
EXTRA, SOURCES = [], []


def load(rel, n_rows):
    """The stored rd() on one new source file, after its md5 and its row count are checked."""
    path = os.path.join(RES, rel)
    m = md5_file(path)
    assert m == NEW_MD5[rel], f'{rel}: md5 {m} is not the pinned one'
    d = rd(rel)
    assert d is not None and len(d) == n_rows, f'{rel}: {None if d is None else len(d)} rows, {n_rows} expected'
    SOURCES.append({'source_file': rel, 'census_version': V_NEW, 'md5': m, 'rows_in_file': n_rows})
    return d


def new(source, experiment, data, encoder, cell, qarm, comp, metric, n, delta, p=np.nan, p_kind='', lo=np.nan, hi=np.nan,
        holm_stored=np.nan, protocol='', note='', *, line, variant, qrole, crole, kind, cls, label_kind='real', reader=None,
        label_key=None, encoder_key=None, cell_part=None, flags=None, fits_group='', pooled_copy_of='', set_aside=''):
    """One new contrast through the stored add(); the extra columns of this folder are kept beside it."""
    assert cclass(comp) == cls, f'comparator class of "{comp}": {cclass(comp)}, expected {cls}'
    add(source, experiment, data, encoder, cell, qarm, comp, metric, n, delta, p, p_kind, lo, hi, holm_stored, protocol, note)
    f = {'run_status': 'post hoc', 'runbook_before_run': 'yes'}        # what the ten folders of stage 1 say of themselves
    f.update(flags or {})
    EXTRA.append({'reader': reader or 'S1:' + source, 'line': line, 'label_kind': label_kind, 'reading_kind': kind,
                  'label_key': str(data) if label_key is None else label_key, 'encoder_key': str(encoder) if encoder_key is None else encoder_key,
                  'cell_part': str(cell) if cell_part is None else cell_part, 'variant': variant, 'qrole': qrole, 'crole': crole,
                  'flags': f, 'fits_group': fits_group, 'pooled_copy_of': pooled_copy_of, 'set_aside': set_aside})


def closed(rel, expected):
    """Close a reader: the number of contrasts it added must be the number the runbook lists."""
    got = len(EXTRA) - sum(s.get('contrasts', 0) for s in SOURCES[:-1])
    assert got == expected, f'{rel}: {got} contrasts added, {expected} expected'
    assert SOURCES[-1]['source_file'] == rel
    SOURCES[-1]['contrasts'] = got


# ---- scale line (files 1 to 4)
SCALE = {   # contrast name of the source -> quantum arm, comparator, comparator class, comparator role
    'C2_primary_Qcv_rule_minus_RBFcv': ('qsvm_cv_rule', 'svm_rbf_cv', TUNED, 'tuned RBF SVM'),
    'C3_Qcv_beta1_minus_RBFcv': ('qsvm_cv_beta1', 'svm_rbf_cv', TUNED, 'tuned RBF SVM'),
    'S1_QC1_rule_minus_RBFcv': ('qsvm_C1_rule', 'svm_rbf_cv', TUNED, 'tuned RBF SVM'),
    'S2_QC1_rule_minus_RBFC1': ('qsvm_C1_rule', 'svm_rbf_C1', UNTUNED, 'RBF SVM at C = 1'),
    'S3_Qsel_minus_RBFwide': ('qsvm_sel', 'svm_rbf_cv_widebw', TUNED, 'tuned RBF SVM'),
    'S4_Qcv_rule_minus_LINcv': ('qsvm_cv_rule', 'svm_linear_cv', TUNED, 'tuned linear SVM'),
    'S5_QC1_beta1_minus_RBFcv': ('qsvm_C1_beta1', 'svm_rbf_cv', TUNED, 'tuned RBF SVM'),
    'C2w': ('qsvm_cv_rule', 'svm_rbf_cv', TUNED, 'tuned RBF SVM'),
    'S3w': ('qsvm_sel', 'svm_rbf_cv_widebw', TUNED, 'tuned RBF SVM'),
}
NOTE_T = 'stored Holm is for the paired t test, over the 11 q of an encoder'
NO_P_T = 'none stored (90 percent interval of the paired t test)'


def scale_rows(rel, d, experiment, protocol_of, kind_of, prep_of):
    for r in d.itertuples():
        qa, cb, cls, crole = SCALE[r.contrast]
        has_p = not pd.isna(r.p_signflip)
        new(rel, experiment, 'insurance', r.model, f'q{r.q_label}', qa, cb, r.metric, r.n_seeds, r.mean_diff,
            r.p_signflip, TWO if has_p else NO_P_T, r.ci90_lo, r.ci90_hi, holm_stored=r.p_ttest_holm, protocol=protocol_of(r),
            note=NOTE_T, line='scale v3', variant=prep_of(r), qrole=qa, crole=crole, kind=kind_of(r), cls=cls)


f = '2026-11_scale_v3_seeds10to19/paired_tests_s10to19.csv'
scale_rows(f, load(f, 924), 'Scale v3 (insurance, q 20 to full), seeds 10 to 19', lambda r: f'seeds 10 to 19/{r.prep}',
           lambda r: K_SEEDS, lambda r: r.prep)
closed(f, 924)
f = '2026-11_scale_v3_seeds10to19/paired_tests_s0to19.csv'
scale_rows(f, load(f, 924), 'Scale v3 (insurance, q 20 to full), seeds 0 to 19 pooled', lambda r: f'seeds 0 to 19 pooled/{r.prep}',
           lambda r: K_POOLED, lambda r: r.prep)
closed(f, 924)

f = '2026-11_scale_v3_widegrid/paired_tests_wide.csv'
d = load(f, 1980)
d['_r'] = d.reading.map({'A': 0, 'B': 1, 'C': 2})
d['_s'] = d.stage.map({0: 0, 1: 1, 2: 2, 3: 3, 9: 4})
assert d['_r'].notna().all() and d['_s'].notna().all()
d = d.sort_values(['_r', '_s'], kind='stable')
scale_rows(f, d, 'Scale v3 on wider tuning grids', lambda r: f'reading {r.reading}/stage {r.stage}',
           lambda r: K_AGAIN if r.stage == 0 else K_AFTER if r.stage == 9 else K_GRID, lambda r: 'train_only')
closed(f, 1980)

for side in ['haswell', 'cooperlake', 'skylakex']:
    for reading in ['A', 'B', 'C']:
        f = f'2026-11_scale_v3_cpu_check/paired_tests_{side}_{reading}.csv'
        scale_rows(f, load(f, 924), 'Scale v3 on three CPU families',
                   lambda r, s=side, g=reading: f'{s}/reading {g}/{r.prep}', lambda r: K_HARD, lambda r: r.prep)
        closed(f, 924)

# ---- two-repetition map on the six finding labels (files 5)
QUANTUM_R = ('r1_', 'r2_')
T_ORDER = ['T-rbf', 'T-best', 'C1-rbf', 'C1-best', 'T-lin', 'T-rbf1', 'T-best-pca', 'T-best-full', 'Tb-rbf', 'Tb-best', 'O-rbf', 'O-best']
T_CLASS = {'svm_rbf_cv': TUNED, 'best:pool': BEST, 'best:pca': BEST, 'best:full': BEST, 'svm_linear_bal': UNTUNED, 'svm_rbf_bal': UNTUNED}
T_QROLE = {'r2_tuned': 'r2 tuned', 'r2_tuned_base': 'r2 tuned', 'r2_C1': 'r2_C1', 'r1_C1': 'r1_C1'}
for name, seeds, kind in [('cells.csv', 'seeds 0 to 9', K_FIRST), ('holdout_cells.csv', 'seeds 10 to 19', K_SEEDS),
                          ('pooled20_cells.csv', '20 seeds pooled', K_POOLED)]:
    f = f'2026-11_two_repetition_finding_labels/{name}'
    d = load(f, 1560)
    q_first, q_second = d['first'].str.startswith(QUANTUM_R), d['second'].str.startswith(QUANTUM_R)
    assert q_first.all() and set(d.contrast[q_second]) == {'R-C1'} and int(q_second.sum()) == 120
    d = d[~q_second].copy()
    d['_c'] = d.contrast.map({c: i for i, c in enumerate(T_ORDER)})
    assert d['_c'].notna().all()
    d = d.sort_values('_c', kind='stable')
    for r in d.to_dict('records'):
        new(f, f'Two-repetition map, six finding labels, {seeds}', r['label'], r['model'], f"q{r['q']}", r['first'], r['second'],
            r['metric'], r['n_seeds'], r['delta_mean'], r['p_signflip_two_sided'], TWO, r['two_lo90'], r['two_hi90'],
            holm_stored=r['p_holm_family'], protocol=seeds, note='stored Holm is over the 10 cells of one label',
            line='two-repetition finding labels', variant='', qrole=T_QROLE[r['first']],
            crole=BEST_ROLE if r['second'].startswith('best:') else r['second'],
            kind=K_GRID if r['first'] == 'r2_tuned_base' else K_CAND if r['contrast'] in ('T-best-pca', 'T-best-full') else kind,
            cls=T_CLASS[r['second']])
    closed(f, 1440)

# ---- two-repetition band cells on the insurance label (files 6 and 7)
B_COMP = {'rbf_rep': ('svm_rbf_cv (stored grid)', TUNED, 'tuned RBF SVM'), 'rbf_wide': ('svm_rbf_cv (wide grid)', TUNED, 'tuned RBF SVM'),
          'svm_linear_bal': ('svm_linear_bal', UNTUNED, 'svm_linear_bal'), 'svm_rbf_bal': ('svm_rbf_bal', UNTUNED, 'svm_rbf_bal'),
          'best:pool': ('best:pool', BEST, BEST_ROLE), 'best:pca': ('best:pca', BEST, BEST_ROLE), 'best:full': ('best:full', BEST, BEST_ROLE)}
B_QROLE = {'r2_rep': 'r2 tuned', 'r2_wide': 'r2 tuned', 'r2_C1': 'r2_C1', 'r2_C1_b0.25': 'r2_C1_b0.25'}
B_SEEDS = {'s0_9': 0, 's10_19': 1, 'pooled20': 2}
B_KIND = {'s0_9': K_FIRST, 's10_19': K_SEEDS, 'pooled20': K_POOLED}
for name, n_file, n_keep, experiment in [
        ('stored_families_cells.csv', 2160, 2160, 'Two-repetition band cells (insurance), stored families refitted'),
        ('cells.csv', 1440, 1080, 'Two-repetition band cells (insurance), wide grids')]:
    f = f'2026-11_bands_two_repetition_widegrid/{name}'
    d = load(f, n_file)
    q_first, q_second = d['first'].str.startswith(QUANTUM_R), d['second'].str.startswith(QUANTUM_R)
    if name == 'cells.csv':
        assert set(d.family[q_second]) == {'DW-q'} and set(d.family[~q_first]) == {'DW-rbf'}
        assert int(q_second.sum()) == 180 and int((~q_first).sum()) == 180
    else:
        assert q_first.all() and not q_second.any()
    d = d[q_first & ~q_second].copy()
    d['_o'] = d.seeds_set.map(B_SEEDS)
    assert d['_o'].notna().all()
    d = d.sort_values('_o', kind='stable')
    first_best = {}                         # quantum role -> the first family against a best classical model, in the order of the file
    for r in d.to_dict('records'):
        comp, cls, crole = B_COMP[r['second']]
        if name == 'cells.csv':
            kind = K_AGAIN if r['family'] == 'R-rbf' else K_GRID
        elif crole == BEST_ROLE and first_best.setdefault(B_QROLE[r['first']], r['family']) != r['family']:
            kind = K_CAND
        else:
            kind = B_KIND[r['seeds_set']]
        new(f, experiment, 'insurance', r['model'], f"q{r['q']}", r['first'], comp, r['metric'], r['n_seeds'], r['delta_mean'],
            r['p_signflip_two_sided'], TWO, r['two_lo90'], r['two_hi90'], holm_stored=r['p_holm_family'],
            protocol=f"{r['seeds_set']}/{r['prep']}", note=f"family {r['family']} of the source; stored Holm is over its 15 cells",
            line='two-repetition bands', variant=r['prep'], qrole=B_QROLE[r['first']], crole=crole, kind=kind, cls=cls)
    closed(f, n_keep)

# ---- favourable regime, engineered labels, map bsp_r2 (files 8, 9, 10)
ENG = 'engineered label (quantum kernel geometry)'
E_CELL = 'bsp_r2, mean over q 4 to 16'
E_NOTE = 'stored Holm is 12 x p, the bound for the 12 feature maps of the parent run; one map chosen from that run'
E_SEEDS = {'s0-9': 0, 's10-19': 1, 's0-19': 2}
E_KIND = {'s0-9': K_FIRST, 's10-19': K_SEEDS, 's0-19': K_POOLED}
E_SEL = ['A (the rule)', 'B (ended fits only, sensitivity)', 'reference: stored run', 'reference: this run with the stored caps',
         'reference: stored quantum SVM against the comparators of selection A']
E_COMP = {   # comparator of the source -> name given to the stored classifier, class, role
    'RBF SVM': ('tuned RBF SVM', TUNED, 'tuned RBF SVM'),
    'RBF SVM, no cap': ('tuned RBF SVM, no cap', TUNED, 'tuned RBF SVM'),
    'linear SVM': ('tuned linear SVM', TUNED, 'tuned linear SVM'),
    'linear SVM, no cap': ('tuned linear SVM, no cap', TUNED, 'tuned linear SVM'),
    'RBF kernel ridge (comparators run)': ('tuned RBF kernel ridge (comparators run)', TUNED, 'RBF kernel ridge'),
    'retuned perceptron (comparators run)': ('retuned perceptron (comparators run)', TUNED, 'perceptron'),
    'retuned gradient boosting (comparators run)': ('retuned gradient boosting (comparators run)', TUNED, 'gradient boosting'),
    'best classical model of the enlarged set (comparators run)': ('best classical model of the enlarged set (comparators run)', BEST, 'best classical model'),
    'best classical model of the enlarged set with the SVMs fitted with no cap': ('best classical model of the enlarged set with the SVMs fitted with no cap', BEST, 'best classical model'),
    'best classical model of the fully enlarged set': ('best classical model of the fully enlarged set', BEST, 'best classical model'),
    'perceptron at the widest stage': ('tuned perceptron at the widest stage', TUNED, 'perceptron'),
    'best classical model with it': ('best classical model with it', BEST, 'best classical model'),
    'best classical model of the comparators run (stored)': ('best classical model of the comparators run (stored)', BEST, 'best classical model'),
}


def engineered_rows(rel, d, experiment, protocol_of, qarm_of, kind_of):
    for r in d.to_dict('records'):
        comp, cls, crole = E_COMP[r['comparator']]
        new(rel, experiment, ENG, r['model'], E_CELL, qarm_of(r), comp, 'accuracy', r['n_seeds'], r['delta_mean'], r['p_two_sided'], TWO,
            holm_stored=r['p_adjusted'], protocol=protocol_of(r), note=E_NOTE, line='favourable regime bsp_r2', variant='',
            qrole='quantum SVM (bsp_r2, tuned)', crole=crole, kind=kind_of(r), cls=cls, label_kind='engineered')


f = '2026-11_favourable_regime_svm_converged/contrasts.csv'
d = load(f, 120)
d['_a'] = d.selection.map({s: i for i, s in enumerate(E_SEL)})
d['_b'] = d.seedset.map(E_SEEDS)
assert d['_a'].notna().all() and d['_b'].notna().all()
d = d.sort_values(['_a', '_b'], kind='stable')
engineered_rows(f, d, 'Favourable regime (engineered labels), SVMs with no iteration cap', lambda r: f"{r['selection']}/{r['seedset']}",
                lambda r: r['quantum_arm'],
                lambda r: E_KIND[r['seedset']] if r['selection'] == E_SEL[0] else K_SELECT if r['selection'] == E_SEL[1] else K_REF)
closed(f, 120)
f = '2026-11_favourable_regime_svm_converged/combined_contrasts.csv'
d = load(f, 6)
d['_b'] = d.seedset.map(E_SEEDS)
assert d['_b'].notna().all()
engineered_rows(f, d.sort_values('_b', kind='stable'), 'Favourable regime (engineered labels), combined comparator set',
                lambda r: f"combined/{r['seedset']}", lambda r: r['quantum_arm'], lambda r: K_SET)
closed(f, 6)
f = '2026-11_favourable_regime_comparators_mlp_ext/lead_widest_stage.csv'
d = load(f, 18)
assert set(d.widest_stage) == {3}
d['_b'] = d.seedset.map(E_SEEDS)
assert d['_b'].notna().all()
engineered_rows(f, d.sort_values('_b', kind='stable'),
                'Favourable regime (engineered labels), perceptron ladder at its widest stage (restated, no new fit)',
                lambda r: f"widest stage 3/{r['seedset']}", lambda r: 'quantum SVM, stored', lambda r: K_REF)
closed(f, 18)

# ---- finite-shot sweep above 64 qubits (file 11) and noise model on all training rows (file 12)
METRIC = {'test_f1': 'f1', 'test_auc': 'auc'}
f = '2026-11_finite_shot_large_q/contrasts.csv'
d = load(f, 520)
assert d.contrast.value_counts().to_dict() == {'q_minus_rbfcv': 220, 'shots_minus_exact': 200, 'auc_minus_half': 100}
d = d[d.contrast == 'q_minus_rbfcv']
assert set(d.p_kind) == {'two_sided'}
for r in d.to_dict('records'):
    qa = f"qsvm_rule ({r['level']})"
    new(f, 'Finite-shot sweep above 64 qubits', 'insurance', r['model'], f"q{r['q']}", qa, 'svm_rbf_cv', METRIC[r['metric']], r['n_seeds'],
        r['delta_mean'], r['p_signflip'], TWO, r['t90_low'], r['t90_high'], holm_stored=r['p_holm'],
        note='stored Holm is over the 10 cells of the level', line='finite-shot sweep', variant='', qrole=qa, crole='tuned RBF SVM',
        kind=K_FIRST, cls=TUNED)
closed(f, 220)
f = '2026-11_noise_v3_all_rows/contrasts.csv'
d = load(f, 52)
assert d.contrast.value_counts().to_dict() == {'q_minus_rbfcv': 28, 'q_minus_noiseless': 24}
d = d[d.contrast == 'q_minus_rbfcv']
for r in d.to_dict('records'):
    qa = f"qsvm ({r['level']}, {r['mode']}, {r['proj']})"
    new(f, 'Noise model at 8 qubits, all training rows', 'insurance', r['model'], f"q{r['q']}", qa, 'svm_rbf_cv', METRIC[r['metric']],
        r['n_seeds'], r['delta_mean'], r['p_signflip'], TWO, r['t90_low'], r['t90_high'], holm_stored=r['p_holm'],
        note='stored Holm is over the 2 cells of the level', line='noise model', variant='', qrole=qa, crole='tuned RBF SVM',
        kind=K_FIRST, cls=TUNED)
closed(f, 28)

# ---- echocardiography on ten new patient splits (file 13): two contrasts per row, intervals, no p
f = '2026-11_echo_new_splits/tasks_by_split.csv'
d = load(f, 80)
NO_P_E = 'none stored (90 percent patient-clustered bootstrap interval)'
for r in d.to_dict('records'):
    for comp, gap, lo, hi in [('rbf_tuned', 'gap_q_rbf', 'gap_lo90', 'gap_hi90'),
                              ('logreg_tuned', 'gap_q_logreg', 'gap_q_logreg_lo90', 'gap_q_logreg_hi90')]:
        new(f, 'Echo cohort, ten new patient splits', r['label'], r['encoder'], f"d={r['d']} N=full", 'quantum (tuned)', comp, 'auc', 1, r[gap],
            np.nan, NO_P_E, r[lo], r[hi], protocol=f"split {r['split_seed']}", note='one split per row; grid frozen as F4 stored it',
            line='echo cohort', variant='', qrole='quantum (tuned)', crole=comp, kind=K_SEEDS, cls=TUNED)
closed(f, 160)

n_stage1 = len(EXTRA)
assert n_stage1 == N_STAGE1 == sum(s['contrasts'] for s in SOURCES) and len(ns['ROWS']) == n_stored + n_stage1

# ---- stage 1 rows under amendment 3: the rows are read as in stage 1; their keys follow the common spelling of their line,
# and each row gets the group of fits it belongs to, its weighting (from the run scripts, lca_models.csv) and its flags
SVC_FILE = '2026-11_favourable_regime_svm_converged/contrasts.csv'
SVC_TAG = dict(zip(E_SEL, ['A', 'B', 'ref-stored', 'ref-caps', 'ref-mixed']))
for r, e in zip(ns['ROWS'][n_stored:], EXTRA):
    sf, fl = r['source_file'], e['flags']
    fl.update(quantum_weighted=1, comparator_weighted=1, mis_scaled_kernel=0, earlier_files_experiment=0, mixed_files_row=0,
              kernel_kind='pure quantum', pooled_cell=0, full_size_mimic=0)
    if e['line'] == 'favourable regime bsp_r2':
        e.update(line='favourable regime', label_key='engineered huang label, map bsp_r2', cell_part='mean over q 4 to 16', qrole='quantum SVM, tuned')
        e['fits_group'] = r['protocol'].rsplit('/', 1)[-1]                       # the seed set
        fl['pooled_cell'] = 1
        if e['crole'] == 'RBF kernel ridge':
            fl['comparator_weighted'] = 0                                         # closed form, no class weights (comparators run, cmp_run.py)
        if sf == SVC_FILE:
            e['reader'] = f"S1:{sf}#{SVC_TAG[r['protocol'].rsplit('/', 1)[0]]}"
    elif e['line'] == 'echo cohort':
        e['line'] = 'stored:2026-11_method_larger_n/S9/B_echo.csv'
    elif e['line'] == 'scale v3':
        fl['full_size_mimic'] = 1
        if sf.startswith(('2026-11_scale_v3_widegrid/', '2026-11_scale_v3_cpu_check/')):
            e['fits_group'] = r['protocol'].split('reading ')[1][0]              # A, B or C
    elif e['line'] == 'two-repetition bands':
        fl['full_size_mimic'] = 1
        e['fits_group'] = r['protocol'].split('/')[0]                           # the seed set
    elif e['line'] == 'two-repetition finding labels':
        fl['full_size_mimic'] = 1
    elif e['line'] == 'finite-shot sweep':
        fl['full_size_mimic'] = int(r['quantum_arm'] == 'qsvm_rule (exact)')
    elif e['line'] == 'noise model':
        fl['full_size_mimic'] = int(r['quantum_arm'].startswith('qsvm (noiseless, exp'))

# ---- the interpreter of the stage 2 readers (lca_readers_stage2.json)
# One JSON object per reader (format: RUNBOOK amendment 3, section "Reader table"). The interpreter below is the only
# code that turns them into rows; it goes through the stored add() like every other reader.
PLACE = re.compile(r'\{([^{}]+)\}')


def as_text(v):
    """A cell value as it is written into names and keys: whole numbers without a decimal point."""
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return ''
        return str(int(v)) if float(v).is_integer() else repr(float(v))
    return str(v)


def render(expr, r):
    """A constant, a template with {column} placeholders, or {"t": template, "map": {...}, "default": ...}."""
    if expr is None or isinstance(expr, (int, float)):
        return expr
    if isinstance(expr, dict):
        key = render(expr['t'], r)
        if key in expr.get('map', {}):
            return expr['map'][key]
        if expr.get('default') is not None:
            return render(expr['default'], r)
        raise KeyError(f'value {key!r} is not in the map of {expr["t"]!r}')
    return PLACE.sub(lambda m: as_text(r[m.group(1)]), expr)


def keep(d, conds):
    m = pd.Series(True, index=d.index)
    for c in conds:
        col, op = c[0], c[1]
        vals = [as_text(v) for v in (c[2] if len(c) > 2 and isinstance(c[2], list) else ([c[2]] if len(c) > 2 else []))]
        s = d[col].map(as_text)
        if op == 'in':
            m &= s.isin(vals)
        elif op == 'not_in':
            m &= ~s.isin(vals)
        elif op == 'startswith':
            m &= s.str.startswith(tuple(vals))
        elif op == 'not_startswith':
            m &= ~s.str.startswith(tuple(vals))
        elif op == 'notnull':
            m &= d[col].notna()
        else:
            raise ValueError(f'unknown condition {c}')
    return m


def number(r, col):
    if col is None:
        return np.nan
    v = r[col]
    return np.nan if (v is None or (isinstance(v, str) and v.strip() == '')) else float(v)


def two_sided(spec, r, delta):
    """The stored rule: the exact two-sided sign-flip p; a one-sided p is doubled in the direction of the difference."""
    kind = spec.get('p_kind')
    if kind is None or spec.get('p') is None:
        return np.nan, spec.get('no_p_kind', 'none stored')
    p = number(r, spec['p'])
    if np.isnan(p):
        return np.nan, spec.get('no_p_kind', 'none stored')
    if kind == 'two':
        return p, TWO
    if kind == 'one':                               # p tests "quantum better" (delta above 0) unless p_direction says otherwise
        better = spec.get('p_direction', 'quantum better') == 'quantum better'
        with_difference = (delta > 0) == better
        if with_difference:
            return min(1.0, 2 * p), ONE
        other = number(r, spec['p_other']) if spec.get('p_other') else np.nan
        if not np.isnan(other):
            return min(1.0, 2 * other), ONE
        LAST_COMPLEMENT[0] = p                         # the stored one-sided p that tests the direction against the observed difference
        return (min(1.0, 2 * (1 - p)) if p < 1 else 1.0), ONE + ' (complement of the stored p, the stored rule of b02_contrasts)'
    raise ValueError(f'p_kind {kind}')


FILES_READ = {}                                      # file -> DataFrame (a file with several readers is loaded once)
LAST_COMPLEMENT = [np.nan]


def read_spec(spec):
    rel = spec['file']
    if rel not in FILES_READ:
        path = os.path.join(RES, rel)
        m = md5_file(path)
        assert m == SPEC_MD5[rel], f'{rel}: md5 {m} is not the pinned one'
        d = rd(rel)
        assert d is not None and len(d) == spec['rows_in_file'], f'{rel}: {None if d is None else len(d)} rows, {spec["rows_in_file"]} expected'
        FILES_READ[rel] = d
    d = FILES_READ[rel]
    assert len(d) == spec['rows_in_file'], f'{spec["id"]}: rows_in_file'
    d = d[keep(d, spec.get('where', []))].copy()
    for i, (col, values) in enumerate(spec.get('order', []) or []):
        rank = {as_text(v): k for k, v in enumerate(values)}
        d[f'_order{i}'] = d[col].map(as_text).map(rank)
        assert d[f'_order{i}'].notna().all(), f'{spec["id"]}: order of {col} does not cover every value'
    if spec.get('order'):
        d = d.sort_values([f'_order{i}' for i in range(len(spec['order']))], kind='stable')
    if spec.get('pair_rows'):                          # a long means table: every pair of one quantum and one classical model inside a cell
        pr = spec['pair_rows']
        qv, cv = [as_text(v) for v in pr['quantum_values']], [as_text(v) for v in pr['classical_values']]
        cells_ = {}                                    # rows of one cell, in the order of the file (no cell column: the selected rows are one cell)
        for rec in d.to_dict('records'):
            cells_.setdefault(tuple(as_text(rec[c]) for c in pr['cell_columns']), []).append(rec)
        recs = []
        for g in cells_.values():
            names = [as_text(x[pr['model_column']]) for x in g]
            assert len(set(names)) == len(names), f'{spec["id"]}: a cell holds a model twice'
            gq, gc = [x for x, nm in zip(g, names) if nm in qv], [x for x, nm in zip(g, names) if nm in cv]
            for rq in gq:
                for rc in gc:
                    rec = dict(rq)
                    rec.update(__q=as_text(rq[pr['model_column']]), __c=as_text(rc[pr['model_column']]), __mq=rq[pr['value_column']], __mc=rc[pr['value_column']],
                               __nq=rq[pr['n_column']] if pr.get('n_column') else np.nan, __nc=rc[pr['n_column']] if pr.get('n_column') else np.nan)
                    recs.append(rec)
        d = pd.DataFrame(recs)
    assert len(d) == spec['rows_qualify'], f'{spec["id"]}: {len(d)} rows qualify, {spec["rows_qualify"]} expected'
    models = spec['models']
    start = len(EXTRA)
    for r in d.to_dict('records'):
        arm, comp = render(spec['arm'], r), render(spec['comparator'], r)
        ma, mc = models[arm], models[comp]
        assert ma['side'] == 'q' and mc['side'] == 'c', f'{spec["id"]}: sides of {arm} and {comp}'
        if spec.get('pair_rows'):
            delta = float(r['__mq']) - float(r['__mc'])
        elif spec.get('delta_from'):
            delta = number(r, spec['delta_from'][0]) - number(r, spec['delta_from'][1])
        else:
            delta = number(r, spec['delta']) * spec.get('delta_sign', 1)
        LAST_COMPLEMENT[0] = np.nan
        p, p_kind = two_sided(spec, r, delta)
        if spec.get('means_only'):
            p, p_kind = np.nan, 'none stored (means of both sides, no paired difference)'
        if spec.get('pair_rows') and spec['pair_rows'].get('n_column'):
            n = int(float(r['__nq']))
            if float(r['__nq']) != float(r['__nc']):
                n = -1                                       # the two means are over different numbers of seeds
        else:
            n = int(number(r, spec['n'])) if isinstance(spec['n'], str) else int(spec['n'])
        aside = ''
        if spec.get('means_only') and (not spec.get('paired', False) or n == -1):
            aside = 'means only: seeds or test rows differ between the two sides'
        for sa in spec.get('set_aside_rows', []) or []:
            if all(as_text(r[c]) == as_text(v) for c, v in sa['match'].items()):
                aside = sa['reason']
        label, encoder, cell = render(spec['label'], r), render(spec['encoder'], r), render(spec['cell'], r)
        metric, variant = render(spec['metric'], r), render(spec.get('variant', ''), r)
        kind = render(spec['reading_kind'], r)
        pooled_of = ''
        for pc in spec.get('pooled_copy_rows', []) or []:
            if all(as_text(r[c]) == as_text(v) for c, v in pc['match'].items()):
                pooled_of = pc['of']
        new(rel, spec['experiment'], label, encoder, cell, arm, comp, metric, n, delta, p, p_kind,
            number(r, spec.get('lo')), number(r, spec.get('hi')), holm_stored=number(r, spec.get('holm_stored')),
            protocol=render(spec.get('protocol', ''), r), note=spec.get('note_short', ''),
            line=spec['line'], variant=variant, qrole=ma['role'], crole=mc['role'], kind=kind, cls=mc['class'],
            label_kind=spec['label_kind'], reader=spec['id'],
            label_key=render(spec.get('label_key', spec['label']), r), encoder_key=render(spec.get('encoder_key', spec['encoder']), r),
            pooled_copy_of=pooled_of, set_aside=aside,
            flags=dict(mis_scaled_kernel=ma.get('mis_scaled', 0), quantum_weighted=ma.get('weighted', '?'), comparator_weighted=mc.get('weighted', '?'),
                       earlier_files_experiment=int(spec.get('earlier_files', 0)), mixed_files_row=int(render(spec.get('mixed_files', 0), r) or 0),
                       kernel_kind=ma.get('kind', 'pure quantum'), pooled_cell=int(spec.get('pooled_cell', 0)), product_circuit=int(ma.get('product_circuit', 0)),
                       full_size_mimic=int(spec.get('full_size_mimic', 0)), quantum_side_kind=spec.get('quantum_side_kind', ''),
                       run_status=spec['run_status'], runbook_before_run=spec.get('runbook_before_run', 'not stated'),
                       one_sided_p_against=LAST_COMPLEMENT[0], means_only=int(bool(spec.get('means_only'))),
                       not_plain_kernel_svm=int(bool(spec.get('quantum_side_kind')))))
        if spec.get('selection_columns'):                  # amendment 11, point 5: picks and weights counted by the source folder per cell and reading
            sc = spec['selection_columns']
            EXTRA[-1]['sel_own'] = (render(sc['kind'], r), int(number(r, sc['fits'])), int(number(r, sc['fits_with_a_quantum_member'])))
    return len(EXTRA) - start


# ------------------------------------------------------------------ step 2b: the readers of stage 2 (amendment 3)
SPEC_PATH = os.path.join(HERE, 'lca_readers_stage2.json')
assert md5_file(SPEC_PATH) == SPEC_FILE_MD5, 'lca_readers_stage2.json is not the committed one'
SPEC_DOC = json.load(open(SPEC_PATH, encoding='utf-8'))
SPECS, SPEC_MD5, STAGE1_DECL = SPEC_DOC['readers'], SPEC_DOC['file_md5'], SPEC_DOC['stage1']['declarations']
POOLED1 = {(m['file'], m['protocol'], m['encoder'], m['comparator']): m['of'] for m in SPEC_DOC['stage1']['pooled_copies']}
hit1 = 0
for r, e in zip(ns['ROWS'][n_stored:], EXTRA):
    k = (r['source_file'], r['protocol'], r['encoder'], r['comparator'])
    if k in POOLED1:
        e['pooled_copy_of'], hit1 = POOLED1[k], hit1 + 1
assert hit1 >= len(POOLED1), f'pooled copies of stage 1: {hit1} rows marked, {len(POOLED1)} listed'
TIMES = SPEC_DOC['first_commit_unix']                      # source file -> unix time of the commit that first added it
# the readers of stage 2b (amendment 5): tables with the means of both sides; fields of stage 2 readers changed by a decision
SPEC2B_PATH = os.path.join(HERE, 'lca_readers_stage2b.json')
assert md5_file(SPEC2B_PATH) == SPEC2B_FILE_MD5, 'lca_readers_stage2b.json is not the committed one'
SPEC2B = json.load(open(SPEC2B_PATH, encoding='utf-8'))
BY_ID = {s['id']: s for s in SPECS}
for rid, fields in SPEC2B['overrides'].items():
    for k, v in fields.items():
        if k == 'models':
            for name, mv in v.items():
                BY_ID[rid]['models'][name].update(mv)
        else:
            BY_ID[rid][k] = v
for f, m in SPEC2B['file_md5'].items():
    assert SPEC_MD5.get(f, m) == m, f
SPEC_MD5 = dict(SPEC_MD5, **SPEC2B['file_md5'])
TIMES = dict(TIMES, **SPEC2B['first_commit_unix'])
N_SPECS_STAGE2 = len(SPECS)
SPECS = SPECS + SPEC2B['readers']
# readers of later stages (amendment 8 onward): files of the same layout, read when they are there, each pinned
LATER_SPEC_FILES = {'lca_readers_stage3.json': 'a7a3b77a9a4a700f5be13a452c1e5227', 'lca_readers_stage3b.json': '8eb0152d0621ca1deb8c45d0394d1b05',
                    'lca_readers_stage3c.json': 'ca07a8e6d80ee34d8274c44cfa0c144c',   # amendment 10
                    'lca_readers_stage4.json': 'dcc13c5ad029d2b6686f5b77365a54d0'}    # amendment 11
IDS_LATER = {}
for later_name, later_md5 in LATER_SPEC_FILES.items():
    later_path = os.path.join(HERE, later_name)
    if not os.path.exists(later_path):
        continue
    assert md5_file(later_path) == later_md5, later_name + ' is not the committed one'
    LATER = json.load(open(later_path, encoding='utf-8'))
    assert not LATER.get('overrides'), 'a later reader file changes readers of an earlier stage'
    for f, m in LATER['file_md5'].items():
        assert SPEC_MD5.get(f, m) == m, f
    SPEC_MD5 = dict(SPEC_MD5, **LATER['file_md5'])
    TIMES = dict(TIMES, **LATER['first_commit_unix'])
    SPECS = SPECS + LATER['readers']
    IDS_LATER.update({s['id']: later_name.replace('lca_readers_', '').replace('.json', '').replace('stage', 'stage ') for s in LATER['readers']})
assert len({s['id'] for s in SPECS}) == len(SPECS)
for spec in SPECS:
    got = read_spec(spec)
    if '--check' in sys.argv:
        print(f"{spec['id']:7s} {got:6d} rows  {spec['file']}")
    SOURCES.append({'source_file': spec['file'], 'census_version': V_NEW, 'md5': SPEC_MD5[spec['file']], 'rows_in_file': spec['rows_in_file'],
                    'contrasts': got, 'reader': spec['id']})
n_new = len(EXTRA)
ROWS = ns['ROWS']
assert len(ROWS) == n_stored + n_new
if '--check' in sys.argv:                                  # structure only: every reader ran and gave its number of rows; nothing is written
    print(f'check: {len(SPECS)} readers of stages 2 and 2b read {n_new - n_stage1} rows; stage 1 rows {n_stage1}; no file written')


# ------------------------------------------------------------------ amendment 7, point 1: arms that select or weight kernels
# Which kernel such an arm used, fit by fit, is in lca_selection_facts.csv (written by lca_selection_G2.py and lca_selection_G4.py from the tracked tables
# and part files); lca_selection_sources.json says which set of fits feeds which source file and protocol.
import csv as _csv
import re as _re
SEL_FACTS = list(_csv.DictReader(open(os.path.join(HERE, 'lca_selection_facts.csv'), encoding='utf-8')))
assert md5_file(os.path.join(HERE, 'lca_selection_facts.csv')) == SELECTION_FACTS_MD5, 'lca_selection_facts.csv is not the committed one'
SEL_SOURCES = json.load(open(os.path.join(HERE, 'lca_selection_sources.json'), encoding='utf-8'))['sources']
SEL_BY = {}
for f in SEL_FACTS:
    SEL_BY.setdefault((f['fit_set'], f['arm']), []).append(f)
SEL_FITSETS = sorted({f['fit_set'] for f in SEL_FACTS}, key=len, reverse=True)
SEL_Q412 = ['2026-11_method_hybrid_kernels_pqk/' + n for n in ('c3_contrasts.csv', 'c12_contrasts.csv', 'h2_contrasts.csv')]
SEL_REPLACES = {'G4-17', 'G4-M51'}        # their blanket rule of amendment 5 is replaced by the rule of amendment 7 (the picks are stored per split)
Q2SAR = '2026-11_method_q2sar_replication/'


def sel_regime(cell, source_file):
    """(lowest q, highest q, size) of a cell text, as in amendment 6, point 4."""
    c = str(cell)
    size = 'full'
    m = _re.search(r'ntrain ?= ?(\w+)', c)
    if m:
        size = 'ntrain ' + m.group(1)
    if c.startswith('label=') and source_file in SEL_Q412:
        return 4, 12, size
    m = _re.search(r'small\(([\d, ]+)\)', c) or _re.search(r'mean over q ([\d, and]+)', c)
    if m:
        qs = [int(v) for v in _re.findall(r'\d+', m.group(1))]
        return min(qs), max(qs), size
    m = _re.search(r'(?<![A-Za-z])q ?=? ?(\d+) ?- ?(\d+)', c)
    if m:
        return int(m.group(1)), int(m.group(2)), size
    m = _re.findall(r'(?<![A-Za-z])q ?=? ?(\d+)(?![\d-])', c)
    if len(m) == 1:
        return int(m[0]), int(m[0]), size
    return None, None, size


# amendment 9, point 1: the flag of a row without a stored pick says which kind of arm it is; point 4: pools without a classical member
SEL_NOT_W, SEL_NOT_P, SEL_QONLY = 'weight on the quantum member not stored', 'pick not stored', 'selection among quantum kernels only'


def sel_not(kind):
    assert kind in ('weights the kernels', 'selects one kernel'), kind
    return SEL_NOT_W if kind == 'weights the kernels' else SEL_NOT_P


SEL_NOW, SEL_NOW_ALL = 'no quantum member with a stored weight in some fits', 'no quantum member with a stored weight in any fit'
assert md5_file(PICKS_FILE) == PICKS_MD5, 'picks_by_row_all.csv of 2026-11_hybrid_selection_picks is not the pinned one'
PICKS = {}
for _r in _csv.DictReader(open(PICKS_FILE, encoding='utf-8')):
    _k = (_r['source_file'], _r['protocol'], _r['data_or_label'], _r['encoder'], _r['cell'], _r['quantum_arm'], _r['comparator'], _r['metric'], int(_r['means_only']))
    assert _k not in PICKS, _k
    PICKS[_k] = _r
PICKS_USED = set()


def picks_key(i):
    r = ROWS[i]
    proto = '' if pd.isna(r['protocol']) else str(r['protocol'])
    return (r['source_file'], proto, str(r['data_or_label']), str(r['encoder']), str(r['cell']), str(r['quantum_arm']), str(r['comparator']), str(r['metric']), int(MEANS_ONLY[i]))


def selection_of(i):
    """selection_tracked(i), and for a row whose pick or weight no tracked table of its own folder holds, what the picks folder read from the part files (amendment 9)."""
    s = selection_tracked(i)
    if s[0] not in (SEL_NOT_W, SEL_NOT_P):
        return s + ('tracked tables of the source folder' if s[0] else '',)
    f = PICKS.get(picks_key(i))
    if f is None or f['resolution'] != 'resolved':
        return s + ('not stored',)
    PICKS_USED.add(picks_key(i))
    kind, cls_, n_fits = s[1], f['status_class'], int(f['fits'])
    src = 'part files, read by 2026-11_hybrid_selection_picks'
    if cls_.startswith('selecting arm'):
        assert kind == 'selects one kernel', (kind, cls_)
        withq, cl = int(f['fits_with_a_quantum_member']), int(f['fits_classical_only'])
        assert withq + cl == n_fits
        st = 'quantum member in every fit' if cl == 0 else 'classical in every fit' if withq == 0 else 'classical member in some fits'
        assert cls_.endswith({'quantum member in every fit': 'quantum member in every fit', 'classical in every fit': 'classical in every fit',
                              'classical member in some fits': 'classical member in some fits'}[st]), (st, cls_)
        return (st, kind, n_fits, withq, cl, f['picks'], src)
    assert cls_.startswith('weighting arm') and kind == 'weights the kernels', (kind, cls_)
    k = int(f['fits_without_a_stored_quantum_member'] or 0)
    st = 'quantum member in every fit' if k == 0 else SEL_NOW_ALL if k == n_fits else SEL_NOW
    assert cls_.endswith({'quantum member in every fit': 'every fit has a stored quantum member', SEL_NOW_ALL: 'no fit has a stored quantum member',
                          SEL_NOW: 'some fits without a stored quantum member'}[st]), (st, cls_)
    text = f"weight on the quantum members: mean {float(f['quantum_weight_mean']):.3f}; no quantum member with a stored weight in {k} of {n_fits} fits"
    return (st, kind, n_fits, n_fits - k, k, text, src)


def selection_tracked(i):
    """What the tracked tables show about the kernel that the arm of row i used: (status, rule kind, fits, fits with a quantum member, fits classical only, picks)."""
    r = ROWS[i]
    own = EXTRA[i - n_stored].get('sel_own') if i >= n_stored else None
    if own is not None:                                 # amendment 11, point 5: the rule of amendments 7 and 9 on the counts of the source folder
        kind, fits, withq = own
        if kind == '':
            return ('', '', 0, 0, 0, '')
        if kind == 'plain average':
            return ('quantum member in every fit', kind, 0, 0, 0, 'plain average: by construction')
        cl, picks = fits - withq, f'{withq} of {fits} fits with a quantum member (qrp_cells.csv of the source folder)'
        if kind == 'weights the kernels':
            return ('quantum member in every fit' if cl == 0 else SEL_NOW_ALL if withq == 0 else SEL_NOW, kind, fits, withq, cl, picks)
        return ('quantum member in every fit' if cl == 0 else 'classical in every fit' if withq == 0 else 'classical member in some fits', kind, fits, withq, cl, picks)
    proto, cell, arm = str(r['protocol'] or ''), str(r['cell']), r['quantum_arm']
    named = []
    for e in SEL_SOURCES:
        if e['source_file'] == r['source_file'] and proto.startswith(e.get('protocol_starts_with') or '') and cell.startswith(e.get('cell_starts_with') or ''):
            named += [fs for fs in SEL_FITSETS if fs in e['fit_set'] and fs not in named]
    facts = [f for fs in named for f in SEL_BY.get((fs, arm), [])]
    if not facts:
        return ('', '', 0, 0, 0, '')                    # no selecting or weighting arm of a set with classical members
    kind = facts[0]['rule_kind']
    if all(int(f['members_classical'] or 0) == 0 for f in facts):       # amendment 9, point 4: a selection, weighting or average among quantum kernels only
        assert all(int(f['members_quantum_or_hybrid'] or 0) > 0 for f in facts)
        return (SEL_QONLY, kind, 0, 0, 0, 'no classical member in the pool')
    if kind == 'plain average':                         # every member has the same positive weight: a quantum member takes part by construction
        assert all(int(f['members_quantum_or_hybrid'] or 0) > 0 for f in facts)
        return ('quantum member in every fit', kind, 0, 0, 0, 'plain average: by construction')
    if all(int(f['fits_not_stored'] or 0) == int(f['fits']) for f in facts):
        return (sel_not(kind), kind, 0, 0, 0, '')
    lo, hi, size = sel_regime(cell, r['source_file'])
    if r['source_file'].startswith(Q2SAR):               # the size text of the q2sar facts is "<mode> angle=<a> leak=<l>"
        variant = EXTRA[i - n_stored]['variant'] if i >= n_stored else ''
        size = (cell.split(' ', 1)[1] if ' ' in cell else cell) + ' ' + variant
        m = _re.match(r'q(\d+) ', cell)
        lo, hi = (int(m.group(1)), int(m.group(1))) if m else (None, None)
    else:
        m = _re.match(r'sample=(draws? [\d-]+)', cell)
        if m:
            size += ' ' + m.group(1)
    hit = [f for f in facts if f['label'] == str(r['data_or_label']) and f['encoder'] == str(r['encoder']) and (f['size'] == size or f['size'].startswith(size + ' '))
           and (lo is None or lo <= int(f['q']) <= hi)]
    if not hit:
        return (sel_not(kind), kind, 0, 0, 0, 'no fact row for this cell')
    fits, withq, cl, ns = (sum(int(f[k] or 0) for f in hit) for k in ('fits', 'fits_with_a_quantum_member', 'fits_classical_only', 'fits_not_stored'))
    picks = '; '.join(f"q{f['q']}: {f['picks']}" for f in hit if f['picks'])
    if ns == fits:
        return (sel_not(kind), kind, fits, 0, 0, picks)
    if withq == 0 and ns == 0:
        return ('classical in every fit', kind, fits, 0, cl, picks)
    if cl > 0 or ns > 0:                                # a weighting arm carries the wording of a weighting arm, whichever table its weights were read from (amendment 9, point 1)
        return (SEL_NOW if kind == 'weights the kernels' else 'classical member in some fits', kind, fits, withq, cl, picks)
    return ('quantum member in every fit', kind, fits, withq, cl, picks)

# ------------------------------------------------------------------ step 3: keys, duplicates, pooled copies (amendment 3, points 3 to 6)
MIXED = ' (earlier mixed files)'
STORED_EARLIER, STORED_MIXED_ENCODER = '2026-11_tier3_labels/', 'medsiglip-448'       # the stored rules of lead_census.py


def stored_parts(r):
    enc = str(r['encoder'])
    if r['source_file'].startswith(STORED_EARLIER) and enc == STORED_MIXED_ENCODER:
        enc += MIXED
    return ['stored:' + r['source_file'], str(r['data_or_label']), enc, r['cell'], str(r['protocol']), r['quantum_arm'], r['comparator'], r['metric']]


def new_parts(r, e):
    enc = e['encoder_key'] + (MIXED if e['flags'].get('mixed_files_row', 0) == 1 else '')
    return [e['line'], e['label_key'], enc, e['cell_part'], e['variant'], e['qrole'], e['crole'], r['metric']]


PARTS = [stored_parts(r) for r in ROWS[:n_stored]] + [new_parts(r, e) for r, e in zip(ROWS[n_stored:], EXTRA)]
KEYS = ['|'.join(p) for p in PARTS]
assert len(set(KEYS[:n_stored])) == n_stored, 'two stored rows share a key'
READER = ['stored:' + r['source_file'] for r in ROWS[:n_stored]] + [e['reader'] for e in EXTRA]
DECL = {rid: {} for rid in set(READER)}
DECL.update({s['id']: s for s in SPECS})
DECL.update(STAGE1_DECL)                                   # 'S1:<file>' -> {'same_fits_as': [...], 'same_fits_within': bool}
for rid, dcl in DECL.items():
    for src in dcl.get('same_fits_as', []) or []:
        assert src in DECL or ('stored:' + src) in DECL or ('S1:' + src) in DECL, f'{rid}: unknown source of the same fits: {src}'
        assert rid not in (DECL.get(src, {}).get('same_fits_as', []) or []), f'{rid} and {src} name each other'


def match_key(i):                                          # cell key without the line, with the number of seeds
    n = ROWS[i]['n_seeds']
    return ('|'.join(PARTS[i][1:]), -1 if pd.isna(n) else int(n))


BY_READER = {}
for i in range(len(ROWS)):
    BY_READER.setdefault(READER[i], {}).setdefault(match_key(i), []).append(i)
TOL = 1e-9
MEANS_ONLY = [0] * n_stored + [int(e['flags'].get('means_only', 0)) for e in EXTRA]
# amendment 5, point 2: a row with a test is never a duplicate of a row without one (a row without a test stores no p: means only or interval only)
NO_TEST = [bool(pd.isna(r['p_two_sided'])) for r in ROWS]
GROUP = [''] * n_stored + [e.get('fits_group', '') for e in EXTRA]


def same_number(i, j):                                     # a reader of a table of rounded means states its own tolerance (amendment 5)
    a, b = ROWS[i]['delta_quantum_minus_comparator'], ROWS[j]['delta_quantum_minus_comparator']
    return not (pd.isna(a) or pd.isna(b)) and abs(a - b) <= DECL.get(READER[i], {}).get('duplicate_tolerance', TOL)


# ---- amendment 9, point 6: one rule for repeats in the whole census
def seed_set(i):
    """The seed set that the protocol of a row names; '' where it names none. Rows whose protocols name different seed sets are not on the same seeds."""
    p = str(ROWS[i]['protocol'] or '')
    m = _re.search(r'seeds? (\d+) to (\d+)', p) or _re.search(r'(?<![A-Za-z0-9])s(\d+)[_-](\d+)(?![0-9])', p)
    if m:
        return f'seeds {int(m.group(1))} to {int(m.group(2))}'
    if _re.search(r'pooled20|20 seeds pooled', p):
        return 'seeds 0 to 19'
    m = _re.search(r'draws? (\d+(?:-\d+)?)', p)
    if m:
        return 'draws ' + m.group(1)
    return ''


SEEDS = [seed_set(i) for i in range(len(ROWS))]


def pair_id(i, j):
    """Identity of a pair of rows of one reader, as lca_repeat_facts.csv writes it."""
    a, b = ROWS[i], ROWS[j]
    t = lambda v: '' if (isinstance(v, float) and pd.isna(v)) else str(v)
    return (READER[i], a['source_file'], t(a['protocol']), t(a['data_or_label']), t(a['encoder']), t(a['cell']), t(a['quantum_arm']), t(a['comparator']), t(a['metric']),
            t(b['protocol']), t(b['quantum_arm']), t(b['comparator']))


# evidence of identical fits, written by script from the tracked per-fit tables: 'other fits' where a stored pick differs in a seed or the two rows are two models
REPEAT_FACTS = {}
_rf = os.path.join(HERE, 'lca_repeat_facts.csv')
if os.path.exists(_rf):
    assert REPEAT_FACTS_MD5 == 'TO_PIN' or md5_file(_rf) == REPEAT_FACTS_MD5, 'lca_repeat_facts.csv is not the committed one'
    for _r in _csv.DictReader(open(_rf, encoding='utf-8')):
        _k = (_r['reader'], _r['source_file'], _r['protocol'], _r['data_or_label'], _r['encoder'], _r['cell'], _r['quantum_arm'], _r['comparator'], _r['metric'],
              _r['protocol_of_the_earlier_row'], _r['quantum_arm_of_the_earlier_row'], _r['comparator_of_the_earlier_row'])
        assert _k not in REPEAT_FACTS, _k
        REPEAT_FACTS[_k] = _r['evidence']
PAIRS_SEEN = []                                             # every pair the one rule looked at inside a reader (same key, number of seeds, difference, fits group)


def repeats(one_rule):
    """Duplicates by the rule before amendment 9 (one_rule False: declared readers, no seed sets, no picks) or by the one rule of amendment 9."""
    counted, reason, dup_of, why, swap = [1] * len(ROWS), [''] * len(ROWS), [''] * len(ROWS), [''] * len(ROWS), {}
    for i in range(n_stored, len(ROWS)):
        dcl = DECL.get(READER[i], {})
        k = match_key(i)
        hit = None
        for src in dcl.get('same_fits_as', []) or []:
            src_id = src if src in DECL else 'stored:' + src if ('stored:' + src) in DECL else 'S1:' + src
            for j in BY_READER.get(src_id, {}).get(k, []):
                if same_number(i, j) and (GROUP[i] == '' or GROUP[j] == '' or GROUP[i] == GROUP[j]):
                    if one_rule and SEEDS[i] and SEEDS[j] and SEEDS[i] != SEEDS[j]:
                        continue                            # other seeds cannot be the same fits
                    if NO_TEST[j] and not NO_TEST[i]:       # the same fits, stored here with their test: the untested copy is the duplicate
                        swap.setdefault(j, i)
                        continue
                    hit = j
                    break
            if hit is not None:
                why[i] = 'declared: the same fits as another reader'
                break
        if hit is None and (one_rule or dcl.get('same_fits_within')):
            for j in BY_READER[READER[i]][k]:
                if j < i and same_number(i, j) and GROUP[i] == GROUP[j]:
                    if one_rule:
                        ev = 'other seeds' if SEEDS[i] != SEEDS[j] else REPEAT_FACTS.get(pair_id(i, j), '')
                        PAIRS_SEEN.append((i, j, ev))
                        if ev == 'other seeds' or ev.startswith('other fits'):
                            continue
                    if NO_TEST[j] and not NO_TEST[i]:
                        swap.setdefault(j, i)
                        continue
                    hit = j
                    why[i] = 'repeat inside the reader'
                    break
        if hit is not None:
            counted[i], reason[i] = 0, 'duplicate: the same fits as a row of ' + ROWS[hit]['source_file']
            dup_of[i] = f"{ROWS[hit]['source_file']} [{ROWS[hit]['protocol']}]"
    for j, i in sorted(swap.items()):                      # identical fits stored once with a test and once without: counted once, with the test
        assert j >= n_stored, 'a stored row would be set aside'
        if counted[j] and counted[i]:
            counted[j], reason[j] = 0, 'duplicate: the same fits as a row of ' + ROWS[i]['source_file'] + ', which stores their test'
            dup_of[j] = f"{ROWS[i]['source_file']} [{ROWS[i]['protocol']}]"
            why[j] = 'untested copy of a tested row'
    return counted, reason, dup_of, why


OLD_COUNTED = repeats(False)[0]
counted, reason, dup_of, WHY = repeats(True)
# what the one rule moves, per reader (amendment 9: each change reported apart)
_ev = {}
for i, j, ev in PAIRS_SEEN:
    _ev.setdefault(i, []).append(ev)
CHANGES = {}
for i in range(n_stored, len(ROWS)):
    if OLD_COUNTED[i] == counted[i]:
        continue
    t = CHANGES.setdefault(READER[i], dict(reader=READER[i], source_file=ROWS[i]['source_file'], means_only=MEANS_ONLY[i], declared_repeats_before=int(bool(
        DECL.get(READER[i], {}).get('same_fits_within'))), returns_other_seeds=0, returns_other_picks_or_models=0, returns_other=0, newly_set_aside=0))
    if counted[i]:
        evs = _ev.get(i, [])
        t['returns_other_seeds' if evs and all(e == 'other seeds' for e in evs) else 'returns_other_picks_or_models' if any(e.startswith('other fits') for e in evs)
          else 'returns_other'] += 1
    else:
        t['newly_set_aside'] += 1


def changes_table():
    C = pd.DataFrame(sorted(CHANGES.values(), key=lambda t: (t['means_only'], t['reader'])))
    seen = pd.DataFrame([dict(reader=READER[i], evidence=(ev.split(':')[0] if ev else 'no entry in the facts: equal numbers decide')) for i, j, ev in PAIRS_SEEN])
    P = seen.groupby(['reader', 'evidence']).size().unstack(fill_value=0).reset_index() if len(seen) else pd.DataFrame()
    return C, P


C_TAB, P_TAB = changes_table()                             # here, while the rows are still all there

for i in range(n_stored, len(ROWS)):                       # pooled copies declared for stage 1 rows (amendment 3, point 3, Q4)
    e = EXTRA[i - n_stored]
    if e.get('pooled_copy_of') and counted[i]:
        counted[i], reason[i], dup_of[i] = 0, 'pooled copy: its cells and seeds are read from ' + e['pooled_copy_of'], e['pooled_copy_of']

for i in range(n_stored, len(ROWS)):                       # rows set aside by rule (amendment 5, points 2 and 3)
    e = EXTRA[i - n_stored]
    if e.get('set_aside') and counted[i] and READER[i] not in SEL_REPLACES:
        counted[i], reason[i] = 0, 'set aside: ' + e['set_aside']
SELECTION = [selection_of(i) for i in range(len(ROWS))]    # amendment 7, point 1
for i in range(len(ROWS)):
    if SELECTION[i][0] == 'classical in every fit' and counted[i]:
        assert i >= n_stored, 'a stored row has no quantum member in any fit: it would have to leave the complete version'
        s = SELECTION[i]
        counted[i], reason[i] = 0, f'set aside: the selected kernel is classical in every fit ({s[4]} of {s[2]} fits; picks: {s[5]})'
    if SELECTION[i][0] == SEL_NOW_ALL and counted[i]:
        assert i >= n_stored, 'a stored row has no quantum member with a stored weight in any fit: it would have to leave the complete version'
        s = SELECTION[i]
        counted[i], reason[i] = 0, (f'set aside: no quantum member has a stored weight in any fit ({s[4]} of {s[2]} fits; stored weights are rounded to three decimals and '
                                    f'members at or below 0.02 are not stored; {s[5]})')

if '--check' in sys.argv:                                  # structure only: rows read, duplicates and rows set aside per reader of stage 2b; nothing is written
    C_, P_ = C_TAB, P_TAB
    pd.set_option('display.width', 250); pd.set_option('display.max_rows', 500); pd.set_option('display.max_colwidth', 70)
    print('what the one repeat rule moves, per reader (rows; before: rule of amendments 3 to 8):')
    print(C_.to_string(index=False) if len(C_) else '  nothing')
    print('pairs the one rule looked at inside a reader, by evidence:')
    print(P_.to_string(index=False) if len(P_) else '  none')
    if '--pairs' in sys.argv:                              # temporary list for the scripts that read the stored picks; no difference, sign or p in it
        with open(os.path.join(HERE, '_repeat_pairs.csv'), 'w', newline='') as fh:
            w = _csv.writer(fh)
            w.writerow(['reader', 'declared_same_fits_within', 'means_only', 'same_seed_set', 'seed_set', 'seed_set_of_the_earlier_row', 'n_seeds', 'source_file', 'protocol',
                        'data_or_label', 'encoder', 'cell', 'quantum_arm', 'comparator', 'metric', 'protocol_of_the_earlier_row', 'quantum_arm_of_the_earlier_row',
                        'comparator_of_the_earlier_row'])
            for i in range(n_stored, len(ROWS)):
                for j in BY_READER[READER[i]][match_key(i)]:
                    if j < i and same_number(i, j) and GROUP[i] == GROUP[j]:
                        pid = pair_id(i, j)
                        w.writerow([READER[i], int(bool(DECL.get(READER[i], {}).get('same_fits_within'))), MEANS_ONLY[i], int(SEEDS[i] == SEEDS[j]), SEEDS[i], SEEDS[j],
                                    '' if pd.isna(ROWS[i]['n_seeds']) else int(ROWS[i]['n_seeds'])] + list(pid[1:]))
    print(f'rows of the picks folder: {len(PICKS)}; used to resolve a flagged row: {len(PICKS_USED)}')
    ids2b = [s['id'] for s in SPECS[N_SPECS_STAGE2:]]
    known = set(KEYS[i] for i in range(len(ROWS)) if not MEANS_ONLY[i])
    tab = {rid: [0, 0, 0, 0, 0] for rid in ids2b}
    for i in range(n_stored, len(ROWS)):
        if READER[i] in tab:
            t = tab[READER[i]]
            t[0] += 1
            t[1] += reason[i].startswith('duplicate')
            t[2] += reason[i].startswith('set aside')
            t[3] += bool(counted[i])
            t[4] += bool(counted[i]) and KEYS[i] in known
    print('reader    read  duplicates  set_aside  counted  counted_on_a_cell_key_of_a_tested_row')
    for rid in ids2b:
        print(f'{rid:8s} ' + ' '.join(f'{v:9d}' for v in tab[rid]))
    tot = [sum(t[k] for t in tab.values()) for k in range(5)]
    print('all      ' + ' '.join(f'{v:9d}' for v in tot))
    n_other = sum(1 for i in range(n_stored, len(ROWS)) if READER[i] not in tab and not counted[i])
    import collections as _c
    st = _c.Counter((SELECTION[i][0] or 'no selecting arm', SELECTION[i][1], 'stored' if i < n_stored else 'means only' if MEANS_ONLY[i] else 'paired new', 'counted' if counted[i] else 'not counted')
                    for i in range(len(ROWS)) if SELECTION[i][0])
    print('selection status of the rows of selecting or weighting arms (status, rule kind, block, counted):')
    for k, v in sorted(st.items()):
        print(f'  {v:6d}  ' + ' | '.join(k))
    print(f'rows of stages 1 and 2 not counted: {n_other}')
    sys.exit(0)

reason_all = list(reason)
# rows that are not counted leave the table of contrasts and are written apart
NOT = pd.DataFrame([dict(ROWS[i], reader=READER[i], cell_key=KEYS[i], not_counted_reason=reason[i], same_fits_row=dup_of[i],
                         line=EXTRA[i - n_stored]['line'], label_kind=EXTRA[i - n_stored]['label_kind'])
                    for i in range(n_stored, len(ROWS)) if not counted[i]])
keep_i = [i for i in range(len(ROWS)) if counted[i]]
ROWS[:] = [ROWS[i] for i in keep_i]
KEYS = [KEYS[i] for i in keep_i]
PARTS = [PARTS[i] for i in keep_i]
SELECTION = [SELECTION[i] for i in keep_i]
READER = [READER[i] for i in keep_i]
EXTRA = [EXTRA[i - n_stored] for i in keep_i if i >= n_stored]
n_new = len(EXTRA)

# ------------------------------------------------------------------ step 4: family columns by the stored statements, on the counted rows
exec(FAMILY_CODE, ns)
df = ns['df'].copy()
assert len(df) == n_stored + n_new
old = df.iloc[:n_stored].reset_index(drop=True)
assert list(old.columns) == list(rebuilt.columns)
assert bool(((old == rebuilt) | (old.isna() & rebuilt.isna())).all().all()), 'a stored row moved when the new rows were added'
# a stored source file can also be read by a means-only reader (other score columns, amendment 5): no new row may enter a stored family
FAM_COLS = ['source_file', 'protocol', 'quantum_arm', 'comparator', 'metric']
fam_key = df[FAM_COLS].astype(str).agg('|'.join, axis=1)
assert not set(fam_key[:n_stored]) & set(fam_key[n_stored:]), 'a new row entered a family of the stored table'
assert not (set(df.source_file[:n_stored]) & set(df.source_file[n_stored:][np.array([e['flags'].get('means_only', 0) == 0 for e in EXTRA])]))
STORED_COLUMNS = list(df.columns)

# ------------------------------------------------------------------ step 5: the columns of this folder
is_new = np.arange(len(df)) >= n_stored
IDS_2B = {s['id'] for s in SPEC2B['readers']}
stage = ['stored'] * n_stored + ['stage 1' if e['reader'].startswith('S1:') else 'stage 2b' if e['reader'] in IDS_2B else IDS_LATER.get(e['reader'], 'stage 2') for e in EXTRA]
df['census_version'] = np.where(is_new, V_NEW, V_STORED)
df['census_stage'] = stage
df['reader'] = READER
df['source_folder'] = df.source_file.str.split('/').str[0]
F = lambda name, default: [default] * n_stored + [e['flags'].get(name, default) for e in EXTRA]
df['run_status'] = F('run_status', 'not classified (stored census)')
df['runbook_before_run'] = F('runbook_before_run', '')
df['label_kind'] = ['stored'] * n_stored + [e['label_kind'] for e in EXTRA]
df['engineered_label'] = (df.label_kind == 'engineered').astype(int)
df['line'] = ['stored:' + s for s in df.source_file[:n_stored]] + [e['line'] for e in EXTRA]
df['reading_kind'] = ['stored row'] * n_stored + [e['reading_kind'] for e in EXTRA]
df['cell_key'] = KEYS
df['cell_key_without_comparator'] = ['|'.join(p[:6] + [p[7]]) for p in PARTS]     # for the strongest comparator of a cell (amendment 5, point 6)
# version flags: the stored rows by the stored rules (in lca_census.py), the new rows as their readers declare them
for name in ['mis_scaled_kernel', 'earlier_files_experiment', 'mixed_files_row', 'pooled_cell', 'full_size_mimic']:
    df['new_' + name] = [np.nan] * n_stored + [int(e['flags'].get(name, 0) or 0) for e in EXTRA]
qw = [e['flags'].get('quantum_weighted', '?') for e in EXTRA]
cw = [e['flags'].get('comparator_weighted', '?') for e in EXTRA]
df['new_quantum_weighted'] = [''] * n_stored + [str(v) for v in qw]
df['new_comparator_weighted'] = [''] * n_stored + [str(v) for v in cw]
df['new_mixed_weight'] = [np.nan] * n_stored + [int(a in (0, 1) and b in (0, 1) and a != b) for a, b in zip(qw, cw)]
df['new_weighting_established'] = [np.nan] * n_stored + [int(a in (0, 1) and b in (0, 1)) for a, b in zip(qw, cw)]
df['new_kernel_kind'] = [''] * n_stored + [e['flags'].get('kernel_kind', 'pure quantum') for e in EXTRA]
df['quantum_side_kind'] = [''] * n_stored + [e['flags'].get('quantum_side_kind', '') for e in EXTRA]
# rows whose two-sided p is the complement of a stored one-sided p (rule Q7): the stored p is kept for the sensitivity of amendment 4
df['one_sided_p_against'] = STORED_AGAINST + [e['flags'].get('one_sided_p_against', np.nan) for e in EXTRA]
# the exact relation for a complemented one-sided p (amendment 5, point 1): the complete version counts with this column
cm = df.one_sided_p_against.notna()
# the smallest step of the test: 2^-n for an exact sign-flip test over n seeds, 1 / (draws + 1) for the one Monte Carlo table
df['one_sided_step'] = np.where(cm, np.where(df.source_file.isin(list(MC_DRAWS)), df.source_file.map(lambda s: 1.0 / (MC_DRAWS.get(s, 1) + 1)),
                                             0.5 ** df.n_seeds.astype(float)), np.nan)
df['p_two_sided_exact'] = df.p_two_sided
df.loc[cm, 'p_two_sided_exact'] = np.minimum(1.0, 2 * (1 - df.one_sided_p_against[cm] + df.one_sided_step[cm]))
df.loc[cm & (df.delta_quantum_minus_comparator == 0), 'p_two_sided_exact'] = 1.0        # an observed mean of 0 is the centre of the sign-flip distribution
df['means_only'] = [0] * n_stored + [int(e['flags'].get('means_only', 0)) for e in EXTRA]
df['not_plain_kernel_svm'] = [0] * n_stored + [int(e['flags'].get('not_plain_kernel_svm', 0)) for e in EXTRA]
df['product_circuit'] = [0] * n_stored + [int(e['flags'].get('product_circuit', 0)) for e in EXTRA]
# amendment 7, point 1: what the tracked tables show about the kernel a selecting or weighting arm used
df['selection_status'] = [s[0] for s in SELECTION]
df['selection_rule_kind'] = [s[1] for s in SELECTION]
df['selection_fits'] = [s[2] for s in SELECTION]
df['selection_fits_with_a_quantum_member'] = [s[3] for s in SELECTION]
df['selection_fits_classical_only'] = [s[4] for s in SELECTION]
df['selection_picks'] = [s[5] for s in SELECTION]
df['selection_read_from'] = [s[6] for s in SELECTION]
# amendment 7, point 2: the class of a comparator by what it is (the stored name rule stays in comparator_class, for the reproduction of the stored version)
assert md5_file(os.path.join(HERE, 'lca_comparator_classes.json')) == CLASSES_MD5, 'lca_comparator_classes.json is not the committed one'
CLASS_DOC = json.load(open(os.path.join(HERE, 'lca_comparator_classes.json'), encoding='utf-8'))
CLASS_MAP = {}
for c in CLASS_DOC['classes']:
    if c['changed'] == 'yes':
        CLASS_MAP.setdefault((c['source_file'], c['comparator']), []).append((c.get('protocol_ends_with') or '', c['class_by_what_it_is']))


def class_of(sf, comp, proto, cls):
    for suffix, new_class in CLASS_MAP.get((sf, comp), []):
        if str(proto or '').endswith(suffix):
            return new_class
    return cls


df['comparator_class_what_it_is'] = [class_of(sf, comp, pr, cls) for sf, comp, pr, cls in zip(df.source_file, df.comparator, df.protocol, df.comparator_class)]
assert set(df.comparator_class_what_it_is) <= {'untuned, unweighted', 'untuned', 'tuned or matched classical', 'best tuned classical set'}
n_class_changed = int((df.comparator_class_what_it_is != df.comparator_class).sum())
PUBLIC_STORED = ['2026-11_method_mnist_fmnist/comparison.csv', '2026-11_method_mnist_fmnist/big_comparison.csv', '2026-11_method_uci_datasets/comparison.csv',
                 '2026-11_method_larger_n/S9/A_covertype.csv', '2026-11_method_hybrid_kernels_pqk/b01b_cells.csv']
df['label_class'] = np.where(df.census_stage != 'stored', df.label_kind.replace({'benchmark': 'public'}),
                             np.where(df.source_file.isin(PUBLIC_STORED), 'public', np.where(df.experiment.str.contains('planted-signal'), 'planted', 'real')))
first_commit = df.source_file.map(TIMES)
assert first_commit.notna().all(), 'a source file has no commit time in lca_readers_stage2.json'
df['first_commit_unix'] = first_commit.astype('int64')
df['commit_group'] = np.where(df.first_commit_unix < T_STORED - 3600, 'A', np.where(df.first_commit_unix <= T_STORED, 'B', 'C'))

# first and repeat readings: stored rows first, then the new rows by the first commit of their file (amendment 3, point 5)
# (amendment 5, point 2: a means-only row represents a cell only if no other counted row reads it, so the means-only rows come last)
mo, fc = df.means_only.to_numpy(), df.first_commit_unix.to_numpy()
order = sorted(range(n_stored, len(df)), key=lambda i: (int(mo[i]), int(fc[i]), i))
first_seen = dict(zip(KEYS[:n_stored], df.source_file[:n_stored]))
cls_, src_ = ['stored'] * len(df), [''] * len(df)
for i in order:
    k = KEYS[i]
    here = df.source_file.iat[i] + (f' [{df.protocol.iat[i]}]' if df.protocol.iat[i] else '')
    if k in first_seen:
        cls_[i], src_[i] = 'repeat reading', first_seen[k]
    else:
        cls_[i] = 'first reading'
        first_seen[k] = here
df['reading_class'] = cls_
df['first_reading_source'] = src_


def write_gz(frame, name):
    """A deterministic gzip: modification time 0 and a fixed inner name."""
    data = frame.to_csv(index=False).encode('utf-8')
    with open(os.path.join(HERE, name + '.gz'), 'wb') as raw_out:
        with gzip.GzipFile(filename=name, mode='wb', fileobj=raw_out, mtime=0, compresslevel=9) as z:
            z.write(data)
    return hashlib.md5(data).hexdigest(), md5_file(os.path.join(HERE, name + '.gz'))


for r, pe in zip(ROWS, df.p_two_sided_exact):               # the complete version counts with the exact relation (amendment 5, point 1)
    r['p_two_sided'] = pe
exec(FAMILY_CODE, ns)
assert len(ns['df']) == len(df) and (ns['df'].family_size.to_numpy() == df.family_size.to_numpy()).all()
df['p_holm_family_exact'] = ns['df'].p_holm_family.to_numpy()
md5_text, md5_gz = write_gz(df, 'lca_advantages_cells.csv')

# the families and the survivors, by the stored statements (count 1 here, count 2 in distinct_cells/)
F_LINE = "F.to_csv(os.path.join(HERE, 'advantages_families.csv'), index=False)"
S_LINE = "S.to_csv(os.path.join(HERE, 'advantages_survivors.csv'), index=False)"
assert text.count(F_LINE) == 1 and text.count(S_LINE) == 1
i_F, i_S = text.index(F_LINE), text.index(S_LINE)
AFTER = text[i_write + len(WRITE_LINE):i_F] + text[i_F + len(F_LINE):i_S]
for token in ('to_csv', 'open(', '.write(', 'to_json', 'os.remove', 'makedirs'):
    assert token not in AFTER, f'the executed stored text would write: {token}'
AFTER_CODE = compile(AFTER, STORED_SCRIPT + ' (families and survivors)', 'exec')
# every counted row, with the p of the exact relation and the class of the comparator by what it is (the complete version)
ALL_ROWS = [dict(r, comparator_class=c) for r, c in zip(ROWS, df.comparator_class_what_it_is)]
MO = df.means_only.to_numpy()
assert df.groupby(FAM_COLS, dropna=False).means_only.nunique().max() == 1, 'a family holds paired rows and means-only rows'
D2 = os.path.join(HERE, 'distinct_cells')
os.makedirs(D2, exist_ok=True)


def block(keep, folder, suffix, families):
    """The stored statements on one block of rows: the table with the stored columns, and for the paired block its families and survivors."""
    ROWS[:] = [r for r, k in zip(ALL_ROWS, keep) if k]
    exec(FAMILY_CODE, ns)
    data = ns['df'].to_csv(index=False).encode('utf-8')
    name = 'advantages_cells' + suffix + '.csv'
    with open(os.path.join(folder, name + '.gz'), 'wb') as raw_out:
        with gzip.GzipFile(filename=name, mode='wb', fileobj=raw_out, mtime=0, compresslevel=9) as z:
            z.write(data)
    if families:
        exec(AFTER_CODE, ns)
        ns['F'].to_csv(os.path.join(folder, 'advantages_families.csv'), index=False)
        ns['S'].to_csv(os.path.join(folder, 'advantages_survivors.csv'), index=False)
    return len(ROWS)


first_ = np.array([c != 'repeat reading' for c in cls_])
n_paired_1 = block(MO == 0, HERE, '', True)                # count 1 of the paired block (the headline, amendment 6)
n_paired_2 = block((MO == 0) & first_, D2, '', True)       # count 2: Holm inside what remains of each family
n_means_1 = block(MO == 1, HERE, '_means_only', False)     # the pairings stored as means only, every pairing
n_means_2 = block((MO == 1) & first_, D2, '_means_only', False)   # and those on cells that no paired row reads
ROWS[:] = ALL_ROWS
write_gz(NOT, 'lca_not_counted.csv')
C_TAB.to_csv(os.path.join(HERE, 'lca_repeat_changes.csv'), index=False)
P_TAB.to_csv(os.path.join(HERE, 'lca_repeat_pairs_by_evidence.csv'), index=False)

S = []
for sf, g in df.iloc[:n_stored].groupby('source_file', sort=False):
    path = os.path.join(RES, sf)
    S.append({'source_file': sf, 'census_version': V_STORED, 'md5': md5_file(path), 'rows_in_file': len(pd.read_csv(path)),
              'contrasts': len(g), 'reader': 'stored'})
S = pd.DataFrame(S + SOURCES)
S['reader'] = S['reader'].fillna('')
S.loc[S.reader == '', 'reader'] = 'S1:' + S.source_file[S.reader == '']
S = S.rename(columns={'contrasts': 'rows_read'})
base = lambda x: x.str.split('#').str[0]                   # the selections of one stage 1 file are one source
by_reader = df.groupby(base(df.reader), sort=False)
S['counted'] = S.reader.map(by_reader.size()).fillna(0).astype(int)
S.loc[S.reader == 'stored', 'counted'] = S.rows_read[S.reader == 'stored']
S['duplicates'] = S.reader.map(NOT[NOT.not_counted_reason.str.startswith('duplicate')].groupby(base(NOT.reader)).size() if len(NOT) else pd.Series(dtype=int)).fillna(0).astype(int)
S['pooled_copies'] = S.reader.map(NOT[NOT.not_counted_reason.str.startswith('pooled')].groupby(base(NOT.reader)).size() if len(NOT) else pd.Series(dtype=int)).fillna(0).astype(int)
S['set_aside'] = S.reader.map(NOT[NOT.not_counted_reason.str.startswith('set aside')].groupby(base(NOT.reader)).size() if len(NOT) else pd.Series(dtype=int)).fillna(0).astype(int)
S['means_only_counted'] = S.reader.map(df[df.means_only == 1].groupby(base(df.reader[df.means_only == 1])).size()).fillna(0).astype(int)
S['first_readings'] = S.reader.map(by_reader.reading_class.apply(lambda s: int((s == 'first reading').sum()))).fillna(0).astype(int)
S['repeat_readings'] = S.reader.map(by_reader.reading_class.apply(lambda s: int((s == 'repeat reading').sum()))).fillna(0).astype(int)
S['first_commit_unix'] = S.source_file.map(TIMES).astype('int64')
S['commit_group'] = np.where(S.first_commit_unix < T_STORED - 3600, 'A', np.where(S.first_commit_unix <= T_STORED, 'B', 'C'))
S.to_csv(os.path.join(HERE, 'lca_sources.csv'), index=False)

nw = df[is_new]
print(f'\nstored rows {n_stored}; new rows read {len(NOT) + n_new}: counted {n_new} ({int((nw.census_stage == "stage 1").sum())} of stage 1, '
      f'{int((nw.census_stage == "stage 2").sum())} of stage 2, {int((nw.census_stage == "stage 2b").sum())} of stage 2b, {int((nw.census_stage == "stage 3").sum())} of stage 3), not counted {len(NOT)} '
      f'(duplicates {int(NOT.not_counted_reason.str.startswith("duplicate").sum()) if len(NOT) else 0}, pooled copies '
      f'{int(NOT.not_counted_reason.str.startswith("pooled").sum()) if len(NOT) else 0}, set aside '
      f'{int(NOT.not_counted_reason.str.startswith("set aside").sum()) if len(NOT) else 0}); means only among the counted {int(df.means_only.sum())}; first readings '
      f'{int((nw.reading_class == "first reading").sum())}, repeat readings {int((nw.reading_class == "repeat reading").sum())}')
print(f'rows whose comparator class changes with amendment 7: {n_class_changed}; rows by selection status: {df.selection_status[df.selection_status != ""].value_counts().to_dict()}')
print(f'paired block: {n_paired_1} rows, {n_paired_2} in count 2; means-only block: {n_means_1} pairings, {n_means_2} on cells that no paired row reads; '
      f'untested copies of tested fits set aside: {sum(1 for r_ in reason_all if r_.endswith("stores their test"))}')
print('md5 of the table text', md5_text, '| md5 of lca_advantages_cells.csv.gz', md5_gz)
print('lca_advantages finished')
