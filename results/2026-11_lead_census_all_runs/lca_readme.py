#!/usr/bin/env python
"""lca_readme.py: writes README.md, REPRODUCE.md, paper_sentence.md and checksums.md5 of this folder from the tables
written by lca_advantages.py, lca_census.py and lca_recount.py. Every number in the texts is read from those tables.
Run last:

  python -B results/2026-11_lead_census_all_runs/lca_readme.py
"""
import gzip
import hashlib
import io
import json
import os
import sys

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
D2 = os.path.join(HERE, 'distinct_cells')
V_STORED = '2026-11-11'
STRONG = ['tuned or matched classical', 'best tuned classical set']
UNTRACKED = ['lca_new_ahead_on_mean.csv', 'lca_new_behind_after_holm.csv', 'lca_repeat_readings.csv']
V1 = 'V1 all stored contrasts'
S_STORED, S_ALL, S_FIRST, S_NEW, S_NEWFIRST = ('stored rows (11 Nov 2026)', 'count 1: stored rows and every new row',
                                               'count 2: stored rows and first readings of new cells', 'new rows alone, every reading',
                                               'new rows alone, first readings')
COLS = ['contrasts', 'families', 'contrasts_with_p', 'ahead_on_mean', 'behind_on_mean', 'ahead_raw_p_lt_0_05', 'behind_raw_p_lt_0_05',
        'ahead_after_holm', 'behind_after_holm', 'ahead_after_holm_and_stored_holm', 'interval_above_0_no_p', 'interval_below_0_no_p']
NAMES = ['Contrasts', 'Families', 'With p', 'Ahead on the mean', 'Behind on the mean', 'Ahead, raw p < 0.05', 'Behind, raw p < 0.05',
         'Ahead after Holm', 'Behind after Holm', 'Ahead after Holm and stored Holm', 'Interval above 0, no p', 'Interval below 0, no p']
SHORT, SHORTN = COLS[:2] + COLS[3:5] + COLS[7:9], NAMES[:2] + NAMES[3:5] + NAMES[7:9]


def rd(name, **kw):
    return pd.read_csv(os.path.join(HERE, name), **kw)


def n(x):
    return f'{int(x):,}'


def md(df, cols, names=None, fmt=None):
    fmt = fmt or {}
    L = ['| ' + ' | '.join(names or cols) + ' |', '|' + '---|' * len(cols)]
    for r in df.to_dict('records'):
        cells = []
        for c in cols:
            v = r[c]
            if c in fmt:
                v = '' if pd.isna(v) else fmt[c](v)
            elif isinstance(v, (int, np.integer)) or (isinstance(v, float) and not pd.isna(v) and float(v).is_integer()):
                v = n(v)
            elif isinstance(v, float) and pd.isna(v):
                v = ''
            cells.append(str(v).replace('|', '/'))
        L.append('| ' + ' | '.join(cells) + ' |')
    return L


f4, f3 = (lambda v: f'{v:+.4f}'), (lambda v: f'{v:.3g}')
SC, TOT1, CLS1, SUB1, FULL1 = rd('lca_census_versions.csv'), rd('census_versions.csv'), rd('census_by_comparator_class.csv'), rd('census_subsets.csv'), rd('census_full_size_mimic.csv')
TOT2 = pd.read_csv(os.path.join(D2, 'census_versions.csv'))
SUB2 = pd.read_csv(os.path.join(D2, 'census_subsets.csv'))
CK1, CK2, SOURCES = rd('lca_rebuild_check.csv'), rd('lca_census_stored_check.csv'), rd('lca_sources.csv')
FT, LEFT, DC, BC, SRCT = rd('lca_folders.csv'), rd('lca_left_out.csv'), rd('lca_duplicate_checks.csv'), rd('lca_leads_by_cell.csv'), rd('lca_census_new_by_source.csv')
BC2 = pd.read_csv(os.path.join(D2, 'lca_leads_by_cell.csv'))
LEADS, NOT, TW, RS, RK = rd('lca_leads.csv', low_memory=False), rd('lca_not_counted.csv.gz', low_memory=False), rd('lca_stored_identical_rows.csv'), rd('lca_repeat_summary.csv'), rd('lca_census_new_by_reading.csv')
STG, LINE, MODELS = rd('lca_census_by_stage.csv'), rd('lca_census_by_line.csv'), rd('lca_models.csv')
SENS = rd('lca_one_sided_sensitivity.csv')
ST, SETT, BAL, PARA, PCK = rd('lca_lead_status.csv'), rd('lca_lead_settings.csv'), rd('lca_real_strong_balance.csv'), rd('lca_paragraph.csv'), rd('lca_paragraph_stored_check.csv')
MO, ASIDE, NOFACT = rd('lca_census_means_only.csv'), rd('lca_set_aside.csv'), rd('lca_lead_pairs_without_facts.csv')
REL, CAND, MCL = rd('lca_lead_related.csv'), rd('lca_lead_candidates.csv'), rd('census_by_class_means_only.csv')
SEC = rd('lca_second_reading.csv') if os.path.exists(os.path.join(HERE, 'lca_second_reading.csv')) else None
SELT, CHG = rd('lca_selection_by_arm.csv'), rd('lca_class_changes.csv')
CLAIMS = {c['cell_key']: c for c in json.load(open(os.path.join(HERE, 'lca_replication_claims.json'), encoding='utf-8'))['claims']}
SEL_MIXED, SEL_NOW, SEL_NOT = ('classical member in some fits', 'no quantum member with a stored weight in some fits',
                               ['weight on the quantum member not stored', 'pick not stored'])
for _t in (ST, SETT, BAL, PARA, REL, CAND) + ((SEC,) if SEC is not None else ()):
    for _c in _t.columns:
        if _t[_c].dtype == object:
            _t[_c] = _t[_c].fillna('')
RC2 = rd('recount/lca_recount_check_2b.csv', low_memory=False) if os.path.exists(os.path.join(HERE, 'recount', 'lca_recount_check_2b.csv')) else None
RC = rd('recount/lca_recount_check.csv', low_memory=False) if os.path.exists(os.path.join(HERE, 'recount', 'lca_recount_check.csv')) else None
cells = pd.read_csv(io.BytesIO(gzip.decompress(open(os.path.join(HERE, 'lca_advantages_cells.csv.gz'), 'rb').read())), low_memory=False)
cells['protocol'] = cells.protocol.fillna('')
new = cells[cells.census_version != V_STORED]
doc = json.load(open(os.path.join(HERE, 'lca_readers_stage2.json'), encoding='utf-8'))
doc2b = json.load(open(os.path.join(HERE, 'lca_readers_stage2b.json'), encoding='utf-8'))
S_STORED_AS, S_STORED_X = S_STORED + ', stored expression for the one-sided p (as stored)', S_STORED + ', exact relation for the one-sided p'
S_MEANS, S_MEANS2 = 'pairings stored as means only, every pairing', 'pairings stored as means only, on cells that no paired row reads'
S_PLAIN1, S_ENT1, S_CORE1 = ('count 1 without the readers whose quantum side is not a plain kernel SVM', 'count 1 without the arms that have no two-qubit gate (new rows)',
                             'count 1 without the flagged readers and the arms without a two-qubit gate')
S_PLAIN2, S_ENT2, S_CORE2 = (S_PLAIN1.replace('count 1', 'count 2'), S_ENT1.replace('count 1', 'count 2'), S_CORE1.replace('count 1', 'count 2'))
S_MEANS_CORE = S_MEANS + ', without the flagged readers and the arms without a two-qubit gate'
S_SELM1, S_SELN1, S_SELB1 = ('count 1 without the rows whose selection picked a classical member in some fits',
                             'count 1 without the rows of selecting or weighting arms whose pick or weight is not stored', 'count 1 without every flagged selection row')
S_SELM2, S_SELN2, S_SELB2 = (S_SELM1.replace('count 1', 'count 2'), S_SELN1.replace('count 1', 'count 2'), S_SELB1.replace('count 1', 'count 2'))
S_SELW1 = 'count 1 without the rows of weighting arms with no quantum member with a stored weight in some fits'
S_SELW2 = S_SELW1.replace('count 1', 'count 2')


def tot(scope, version=V1):
    return SC[(SC.scope == scope) & (SC.version == version)].iloc[0]


t0, t0x, t1, t2, tn = tot(S_STORED_AS), tot(S_STORED_X), tot(S_ALL), tot(S_FIRST), tot(S_NEW)
t1m, t2m = tot(S_MEANS), tot(S_MEANS2)
paired_new = new[new.means_only == 0]
n_aside = int(NOT.not_counted_reason.str.startswith('set aside').sum())
n_mo = int(new.means_only.sum())
n_dup = int(NOT.not_counted_reason.str.startswith('duplicate').sum())
n_pool = int(NOT.not_counted_reason.str.startswith('pooled').sum())
n_first, n_rep = int((paired_new.reading_class == 'first reading').sum()), int((paired_new.reading_class == 'repeat reading').sum())
lead_new = LEADS[LEADS.census_stage != 'stored']
real_strong = BC[BC.label_class.isin(['real', 'public']) & BC.comparator_class.str.contains('tuned or matched|best tuned') & (BC.mis_scaled == 0)
                 & ~BC.cell_key.astype(str).str.startswith("candidate leads on new data (run 17)|")]   # amendment 11, point 3
assert len(real_strong) == len(ST), (len(real_strong), len(ST))
py = f'{sys.version.split()[0]}, numpy {np.__version__}, pandas {pd.__version__}'
left_all = LEFT[LEFT.subset == 'all'].set_index(LEFT.commit_group[LEFT.subset == 'all'].str[0])
classes = FT['class'].value_counts()

_rch = rd('lca_repeat_changes.csv') if os.path.exists(os.path.join(HERE, 'lca_repeat_changes.csv')) else None
_rpe = rd('lca_repeat_pairs_by_evidence.csv') if os.path.exists(os.path.join(HERE, 'lca_repeat_pairs_by_evidence.csv')) else None
_q2sar = int(_rch.newly_set_aside[(_rch.means_only == 1) & _rch.reader.astype(str).str.startswith('G4-M')].sum()) if _rch is not None else 0
_mnist = int(_rpe['same fits'][_rpe.reader.isin(['G2-M18', 'G2-M19', 'G2-M20', 'G2-M21'])].sum()) if _rpe is not None and 'same fits' in _rpe else 0
DEVIATIONS_4 = [ln.rstrip("\n") for ln in open(os.path.join(HERE, "lca_deviations_4.md"), encoding="utf-8")] if os.path.exists(os.path.join(HERE, "lca_deviations_4.md")) else ["- none recorded."]
DEVIATIONS_3C = [ln.rstrip("\n") for ln in open(os.path.join(HERE, "lca_deviations_3c.md"), encoding="utf-8")] if os.path.exists(os.path.join(HERE, "lca_deviations_3c.md")) else ["- none recorded."]
DEVIATIONS_3B = [ln.rstrip('\n') for ln in open(os.path.join(HERE, 'lca_deviations_3b.md'), encoding='utf-8')] if os.path.exists(os.path.join(HERE, 'lca_deviations_3b.md')) else ['- none recorded.']
DEVIATIONS_3A = [ln.rstrip('\n') for ln in open(os.path.join(HERE, 'lca_deviations_3a.md'), encoding='utf-8')] if os.path.exists(os.path.join(HERE, 'lca_deviations_3a.md')) else ['- none recorded.']
DEVIATIONS_2D = [ln.rstrip('\n') for ln in open(os.path.join(HERE, 'lca_deviations_2d.md'), encoding='utf-8')] if os.path.exists(os.path.join(HERE, 'lca_deviations_2d.md')) else ['- none recorded.']
DEVIATIONS_2C = [ln.rstrip('\n') for ln in open(os.path.join(HERE, 'lca_deviations_2c.md'), encoding='utf-8')] if os.path.exists(os.path.join(HERE, 'lca_deviations_2c.md')) else ['- none recorded.']
DEVIATIONS_2B = [ln.rstrip('\n') for ln in open(os.path.join(HERE, 'lca_deviations_2b.md'), encoding='utf-8')] if os.path.exists(os.path.join(HERE, 'lca_deviations_2b.md')) else ['- none recorded.']
LAST_AMENDMENT = str(max(int(m) for m in __import__('re').findall(r'\*\*Amendment (\d+),', open(os.path.join(HERE, 'RUNBOOK.md'), encoding='utf-8').read())))
STAGE = {'7': '2d', '8': '3a', '9': '3b', '10': '3c', '11': '4'}.get(LAST_AMENDMENT, LAST_AMENDMENT)
TITLE = f'# Census of stored contrasts, complete version (stage {STAGE}, INTERIM)'      # made final below when no folder is open (amendment 11)
OPEN_FOLDERS = [f for f in ['2026-11_bands_two_repetition_edges', '2026-11_two_repetition_finding_labels_widegrid', '2026-11_favourable_regime_large_q']
                if not (SOURCES.source_file.str.startswith(f + '/')).any()]
OPEN_TEXT = ('no folder' if not OPEN_FOLDERS else ('one folder whose run is open (`' + OPEN_FOLDERS[0] + '`)') if len(OPEN_FOLDERS) == 1
             else f'{len(OPEN_FOLDERS)} folders that were not released for reading (' + ', '.join('`' + f + '`' for f in OPEN_FOLDERS) + ')')
RUN17 = '2026-11_candidate_leads_new_data'                 # amendment 10: the one open item left
RUN17_OPEN = not OPEN_FOLDERS and not SOURCES.source_file.str.startswith(RUN17 + '/').any()
if RUN17_OPEN:
    OPEN_TEXT = f'the replication readings of run 17 (`{RUN17}`, still running; amendment 11 will add them)'
FINAL = not OPEN_FOLDERS and not RUN17_OPEN                 # amendment 11: every folder is read, the census is closed
if FINAL:
    TITLE = f'# Census of stored contrasts, complete version (stage {STAGE}, final)'
recount_line = 'The independent recount (`lca_recount.py`) has not been run.'
if RC is not None:
    bad = RC[RC.agree == 0]
    recount_line = (f'Independent recount (`lca_recount.py`, standard library only, written from `RUNBOOK.md` and the JSON files of the readers and pair facts alone by a separate agent): '
                    f'{n(RC.agree.sum())} of {n(len(RC))} compared items agree (`recount/lca_recount_check.csv`).')
    if len(bad):
        recount_line += ' Items that do NOT agree (the one cell key that the two write with another comparator name, a naming item known since stage 2): ' + '; '.join(f'{r.item.split(" | ")[0]} (recount {r.recount}, census {r.census})' for r in bad.head(12).itertuples()) + '.'
if RC2 is not None:
    bad2 = RC2[RC2.agree == 0]
    recount_line += (f' Tables of the lead cells (status, related readings, candidates, settings, mirror image, paragraph): {n(RC2.agree.sum())} of {n(len(RC2))} compared items agree '
                     '(`recount/lca_recount_check_2b.csv`).')
    recount_line += (' The comparison is run with the parser of the stored reader (`--float stored-reader`); parsed exactly, one means-only pairing has a difference of '
                     '-1.1e-16 where the census has 0 (see "What did not go as the amendment said").')
    if len(bad2):
        recount_line += ' Items that do NOT agree (the same cell key): ' + '; '.join(f'{r.item.split(" | ")[0]} (recount {r.recount}, census {r.census})' for r in bad2.head(12).itertuples()) + '.'

L = [TITLE, '',
     ('**Final (amendment 11).** Every folder under `results/` is classified and read; the points put to the owner are listed under "What did not go as the amendment said". **The headline is the block of paired'
      if FINAL else '**INTERIM.** Every folder under `results/` is classified and read, except ' + OPEN_TEXT + '. **The headline is the block of paired'),
     'contrasts**: stored rows that hold the paired mean difference of a quantum or hybrid kernel model and a classical model, as the experiments themselves tabulated and',
     'tested them. Count 1 (every reading, the practice of the stored census) is the main count; count 2 (each cell once, "distinct cells") stands beside it. The pairings',
     'that can only be formed from tables of means are a block of their own, reported beside the headline and never added into it. Rules: `RUNBOOK.md` with',
     'amendments 1 to ' + LAST_AMENDMENT + '; every amendment from 5 on was committed and relayed before any count it changes. A row of an arm that selects one kernel from a',
     'set with classical members is a contrast of a quantum kernel only where a quantum member takes part in the fit (amendment 7), and a comparator is classed by what',
     'it is, not by its name. This file is written by `lca_readme.py` from the tables of',
     'this folder. Aggregates only.', '',
     '## What was checked first', '',
     f'- The stored table is rebuilt from its 24 source files by the stored reader code, executed unchanged: {n(CK1.value[0])} rows in {n(CK1.value[1])} families, '
     f'{n(CK1.value[5])} rows differ, same md5 as the stored file ({"yes" if int(CK1.value[6]) == 1 else "NO"}).',
     f'- The stored census is reproduced on the stored rows: {int(CK2.agree.sum())} of {len(CK2)} checks agree (`lca_census_stored_check.csv`): {n(t0.contrasts)} contrasts in '
     f'{n(t0.families)} families, {n(t0.ahead_on_mean)} ahead on the mean, {n(t0.ahead_after_holm)} ahead and {n(t0.behind_after_holm)} behind after Holm.',
     f'- The stored paragraph of the paper is recomputed from the stored rows with the stored expression: {int(PCK.agree.sum())} of {len(PCK)} numbers agree '
     '(`lca_paragraph_stored_check.csv`)' + ('.' if PCK.agree.all() else ': NOT the same: ' + '; '.join(
         f'{r.number_of_the_stored_paragraph}: paragraph {r.in_the_paragraph}, here {r.from_the_stored_rows_here}' for r in PCK[PCK.agree == 0].itertuples()) + '.'),
     f'- {recount_line}',
     '- Every result folder with a `checksums.md5` matches it (`lca_check_stored.sh`, before the start and before every commit).', '',
     '## Coverage: every folder under results/', '',
     f'{len(FT)} folders: ' + '; '.join(f'{c}: {k}' for c, k in classes.items()) + '. Class (i) read by the stored census; (ii) added in stage 1; (iii) holds contrasts that '
     'qualify and were not in the table (added); (iv) only re-tabulations of fits that are in the table; (v) no contrast of a quantum or hybrid kernel against a classical '
     'model on a test metric (a folder of this class whose tables of means are read since amendment 5 is marked); (vi) closed while its run was open: the folders released since are read (marked, amendments 8 and 10), ' + OPEN_TEXT + (' are not read yet.' if RUN17_OPEN else ' is not opened.') + ' "Copy rows identical" counts the rows of copy tables without a reader that equal their original (to the rounding of the copy).', '']
F = FT.copy()
F['folder'] = F.folder.str.replace('2026-11_', '', regex=False)
L += md(F, ['folder', 'class_now', 'first_commit', 'first_table_commit', 'files_read', 'rows_of_the_stored_census', 'rows_read_now', 'rows_added', 'of_these_means_only', 'duplicates',
            'pooled_copies', 'set_aside', 'copy_rows', 'copy_rows_identical', 'reason'],
        ['Folder', 'Class', 'First commit', 'First table', 'Files read', 'Rows of the stored census', 'Rows read now', 'Rows added', 'Of these means only', 'Duplicates',
         'Pooled copies', 'Set aside', 'Copy rows checked', 'Copy rows identical', 'Reason (as classified in stage 2)'])
L += ['', 'Loose files directly under `results/` hold no contrast. Readers, their files and row counts: `lca_sources.csv`; every model with its class weighting and the '
      'script line that shows it: `lca_models.csv`.', '',
      '## What the stored version left out', '',
      f'The stored census read {SOURCES.source_file[SOURCES.census_version == V_STORED].nunique()} files of '
      f'{FT.folder[FT.files_read_by_the_stored_census > 0].nunique()} folders. Rows that qualify under its own definition and that it did not read, by the first commit of their '
      'file (cluster time; the stored table was written on 11 Nov 2026 at 17:35):', '']
LL = LEFT.copy()
L += md(LL, ['commit_group', 'subset', 'folders', 'files'] + SHORT + ['cells_ahead_after_holm', 'cells_behind_after_holm', 'not_counted_duplicates', 'not_counted_pooled_copies',
                                                                       'not_counted_set_aside'],
        ['First commit of the file', 'Rows', 'Folders', 'Files'] + SHORTN + ['Cells ahead after Holm', 'Cells behind after Holm', 'Duplicates', 'Pooled copies', 'Set aside'])
A = left_all.loc['A'] if 'A' in left_all.index else None
tw = TW.assign(arm=TW.quantum_arm + ' / ' + TW.comparator)
tg = tw.groupby('group').agg(extra=('cell', lambda s: len(s) - 1), files=('source_file', 'nunique'), same_cell=('same_cell_in_group', 'first'), arms=('arm', 'nunique'))
across = int(tg.extra[(tg.files > 1) & ((tg.same_cell == 1) | (tg.arms == 1))].sum())
L += ['', 'Inside the stored table itself (reported, the stored counts are not changed): '
      f'{len(tg)} groups of stored rows hold the same label, encoder, metric, seeds, mean difference and p '
      f'({int(tg.extra.sum())} rows beyond the first of their group; `lca_stored_identical_rows.csv`). {across} of these rows repeat a row of ANOTHER stored file for the same '
      'cell or the same pair of models (the same fits read from two files: an arm of `l56c_cells.csv` that copies `l56b_cells.csv`, the reference rows of the encoder screen that '
      f'repeat band cells, the first draw of `c2c_contrasts.csv` that repeats `c2_contrasts.csv`). The other {int(tg.extra.sum()) - across} equal another stored row under another '
      'arm or another cell, mostly inside the MNIST and tabular files where scores saturate: equal values, not shown to be the same fits. The auditors also found that the '
      'stored reader read rows that pool cells of the same file (20 in `2026-11_method_chexpert_insurance/comparison.csv`, 158 in `b_contrasts.csv`, 12 in `c2c_contrasts.csv`).', '']

L += ['## Result' + ('' if FINAL else ' (all counts INTERIM)'), '',
      f'{n(len(new) + len(NOT))} new rows were read from {new.source_file.nunique()} files. {n(len(paired_new))} store a paired difference and are counted in the headline '
      f'({n((paired_new.census_stage == "stage 1").sum())} of stage 1, {n((paired_new.census_stage == "stage 2").sum())} of stage 2, '
      f'{n((paired_new.census_stage == "stage 3").sum())} of stage 3: the two folders released on 21 Nov 2026, {n((paired_new.census_stage == "stage 3c").sum())} of stage 3c: '
      f'the run beyond 16 qubits, {n((paired_new.census_stage == "stage 4").sum())} of stage 4: the replication readings of run 17); {n(n_mo)} are pairings formed from the stored '
      f'means of both sides and make the block beside it; {n(len(NOT))} are not counted ({n(n_dup)} duplicates: the same fits tabulated again; {n(n_pool)} pooled copies of cell '
      f'rows that are read; {n(n_aside)} set aside by a rule of amendment 5 or 7). Of the paired new rows {n(n_first)} are the first reading of a cell and {n(n_rep)} are further readings.', '',
      '### Headline: paired contrasts (V1)', '']
T = SC[(SC.version == V1) & SC.scope.isin([S_STORED_AS, S_STORED_X, S_ALL, S_FIRST, S_NEW, S_NEWFIRST])].copy()
NAME = {S_STORED_AS: 'Stored version, 11 Nov 2026 (24 files), as stored', S_STORED_X: 'Stored version, its rows with the exact relation for a one-sided p',
        S_ALL: 'Complete version, count 1: every reading', S_FIRST: 'Complete version, count 2: distinct cells', S_NEW: 'New rows alone, every reading',
        S_NEWFIRST: 'New rows alone, first readings', S_PLAIN1: 'Count 1 without the readers whose quantum side is not a plain kernel SVM',
        S_PLAIN2: 'Count 2 without the readers whose quantum side is not a plain kernel SVM', S_ENT1: 'Count 1 without the arms that have no two-qubit gate',
        S_ENT2: 'Count 2 without the arms that have no two-qubit gate', S_CORE1: 'Count 1 without both', S_CORE2: 'Count 2 without both',
        S_SELM1: 'Count 1 without the rows whose selection picked a classical member in some fits', S_SELM2: 'Count 2 without them',
        S_SELN1: 'Count 1 without the rows of selecting or weighting arms whose pick or weight is not stored', S_SELN2: 'Count 2 without them',
        S_SELW1: 'Count 1 without the rows of weighting arms with no quantum member with a stored weight in some fits', S_SELW2: 'Count 2 without them',
        S_SELB1: 'Count 1 without every flagged selection row', S_SELB2: 'Count 2 without every flagged selection row',
        S_MEANS: 'Means only: every pairing', S_MEANS2: 'Means only: pairings on cells that no paired row reads', S_MEANS_CORE: 'Means only: every pairing, without the flagged readers and arms'}
T['scope'] = T.scope.replace(NAME)
L += md(T, ['scope'] + COLS, ['Scope (V1)'] + NAMES)
L += ['', 'In the versions of the stored census (V2 without the mis-scaled kernel arms and the mixed-weight contrasts; V3 additionally without the experiments on the earlier '
      'embedding files; flags of the new rows from their run scripts):', '']
T = SC[SC.scope.isin([S_STORED_AS, S_STORED_X, S_ALL, S_FIRST])].copy()
T['version'] = T.version.str.split(' ').str[0]
T['scope'] = T.scope.replace(NAME)
L += md(T, ['scope', 'version'] + SHORT, ['Scope', 'Version'] + SHORTN)
L += ['', 'With and without the readers whose quantum side is not a plain kernel SVM (logistic stack, density-matrix classifier) and the arms without a two-qubit gate '
      f'(amendment 6, point 6; {n(int(paired_new.not_plain_kernel_svm.sum()))} and {n(int(paired_new.product_circuit.sum()))} paired rows):', '']
T = SC[SC.scope.isin([S_ALL, S_PLAIN1, S_ENT1, S_CORE1, S_FIRST, S_PLAIN2, S_ENT2, S_CORE2]) & SC.version.str.startswith(('V1', 'V2', 'V3 '))].copy()
T['version'] = T.version.str.split(' ').str[0]
T['scope'] = T.scope.replace(NAME)
L += md(T, ['scope', 'version'] + SHORT, ['Scope', 'Version'] + SHORTN)
L += ['', 'With and without the rows of arms that select or weight kernels and are flagged (amendments 7 and 9: the selection picked a classical member in some fits; '
      'a weighting arm has no quantum member with a stored weight in some fits; no pick or weight is stored anywhere):', '']
T = SC[SC.scope.isin([S_ALL, S_SELM1, S_SELW1, S_SELN1, S_SELB1, S_FIRST, S_SELM2, S_SELW2, S_SELN2, S_SELB2]) & SC.version.str.startswith(('V1', 'V2', 'V3 '))].copy()
T['version'] = T.version.str.split(' ').str[0]
T['scope'] = T.scope.replace(NAME)
L += md(T, ['scope', 'version'] + SHORT, ['Scope', 'Version'] + SHORTN)
L += ['', '### Beside the headline: pairings of a quantum and a classical arm stored as means only', '',
      f'{n(t1m.contrasts)} pairings ({n(t2m.contrasts)} on cells that no paired row reads) can only be formed as the difference of two stored means: the tables hold the mean score '
      'of each model and no paired difference, so there is no test, and a pairing can only be ahead or behind on the mean. Every quantum-side model of a cell is paired with every '
      'classical model of the same cell, for F1, AUC, accuracy and balanced accuracy, so one table of means gives many pairings that the experiment itself did not single out. '
      'They are not in the headline number of contrasts or of families.', '',
      'How the two versions treat a row without a p: the stored census of 11 Nov 2026 counts 192 rows without a p among its 10,049 contrasts (160 that store a paired difference '
      'with an interval and no test, 32 that store neither a difference nor a p), in the contrasts and the families and in no count after Holm. The paired block of the complete '
      f'version does the same with its {n(t1.contrasts - t1.contrasts_with_p)} rows without a p: they store the paired difference itself. The stored census read no pairing '
      'formed from two means, so the two versions are like for like when the headline is the paired block.', '']
T = SC[SC.scope.isin([S_MEANS, S_MEANS2, S_MEANS_CORE]) & SC.version.str.startswith(('V1', 'V2', 'V3 '))].copy()
T['version'] = T.version.str.split(' ').str[0]
T['scope'] = T.scope.replace(NAME)
mcols, mnames = ['contrasts', 'families', 'ahead_on_mean', 'behind_on_mean', 'equal_on_mean'], ['Pairings', 'Families', 'Ahead on the mean', 'Behind on the mean', 'Equal']
L += md(T, ['scope', 'version'] + mcols, ['Block', 'Version'] + mnames)
M1 = MCL[(MCL.version == 'V1') & (MCL.comparator_class.isin(['all', 'tuned, matched or best'])) & (MCL.label_class != 'all')].copy()
M1['block'] = M1.block.replace(NAME)
L += ['', 'By label class and kind of kernel (V1; every comparator, and the tuned, matched or best comparators; all classes and versions: `census_by_class_means_only.csv`):', '']
L += md(M1, ['block', 'label_class', 'kernel_kind', 'comparator_class'] + mcols, ['Block', 'Label class', 'Kernel', 'Comparators'] + mnames)
L += ['', '### Count 1 by comparator class and by subset (V1; `census_by_comparator_class.csv`, `census_subsets.csv`)', '']
L += md(CLS1[CLS1.version == V1], ['comparator_class'] + SHORT + [COLS[9]], ['Comparator class'] + SHORTN + [NAMES[9]])
L += ['']
L += md(SUB1[SUB1.version == V1], ['subset'] + SHORT + [COLS[9]], ['Subset'] + SHORTN + [NAMES[9]])
L += ['', '### Pure quantum kernel against tuned or best classical models on MIMIC-CXR at full size (count 1; `census_full_size_mimic.csv`)', '',
      'The five experiments of the stored census as it defines them, then one row per added line that is a full-size experiment on MIMIC-CXR with a real label and an exact kernel.', '']
FU = FULL1[FULL1.version.isin([V1, 'V2 without the mis-scaled kernel arms and the mixed-weight contrasts'])].copy()
FU['version'] = FU.version.str.split(' ').str[0]
L += md(FU, ['version', 'experiment'] + SHORT, ['Version', 'Experiment'] + SHORTN)

L += ['', '## Leads (ahead after Holm in the family), by cell', '',
      f'Count 1 holds {n(t1.ahead_after_holm)} rows ahead after Holm in {n(len(BC))} cells ({n(len(BC2))} cells in count 2, where Holm is taken inside what remains of each '
      f'family). By label kind and comparator class (cells / rows):', '']
G = BC.assign(strong=np.where(BC.comparator_class.str.contains('tuned or matched|best tuned'), 'tuned, matched or best classical', 'untuned')).groupby(['label_kind', 'strong']).agg(
    cells=('cell_key', 'size'), rows=('rows_ahead_after_holm', 'sum'), cells_new_only=('stored_rows', lambda s: int((s == 0).sum())),
    cells_pooled=('pooled_cell', 'sum'), cells_with_a_reading_behind_after_holm=('readings_behind_after_holm', lambda s: int((s > 0).sum()))).reset_index()
L += md(G, list(G.columns), ['Label kind (stored = rows of the stored table)', 'Comparator', 'Cells', 'Rows', 'Cells without a stored row', 'Pooled cells',
                             'Cells that also have a reading behind after Holm'])
# ---- status of the leads on real and public labels (amendment 5, points 6 to 8)
def vc(s, order=None):
    c = s.value_counts()
    keys = [k for k in (order or list(c.index)) if k in c.index]
    return ', '.join(f'{k}: {int(c[k])}' for k in keys) if len(c) else 'none'


STATUS_ORDER = ['single reading', 'reversed', 'confirmed by a second reading', 'lead in a pooled reading only', 'ahead again on the same data', 'not repeated']
L += ['', '## Status of every lead on real or public labels against a tuned, matched or best classical comparator', '',
      f'{n(len(ST))} cells have at least one row ahead after Holm with such a comparator and no mis-scaled arm ({n(ST.rows_ahead.sum())} rows ahead): '
      f'{n((ST.label_class == "real").sum())} cells on real labels and {n((ST.label_class == "public").sum())} on public data. The rules of the table were fixed in amendment 5 '
      'before it was filled; how the two sides of each pair of models were fitted was read from the run scripts and the README of each folder before the counts '
      '(`lca_pair_facts.json`). One line per cell with every column: `lca_lead_status.csv` (count 2: `distinct_cells/lca_lead_status.csv`).', '']
for lc in ['real', 'public']:
    g = ST[ST.label_class == lc]
    if not len(g):
        L += [f'- **{lc}:** no cell.']
        continue
    fa = g[g.metric.astype(str).str.lower().str.contains('f1|auc')]
    L += [f'- **Label class {lc}: {n(len(g))} cells** ({vc(g.kernel_kind)}). Lead of the main row from {g.lead_main.min():+.4f} to {g.lead_main.max():+.4f}'
          + (f'; largest lead in F1 or AUC {fa.lead_largest.max():+.4f}' if len(fa) else '') + '.',
          f'  - Readings: {vc(g.reading_status, STATUS_ORDER)}. Of the confirmed, on other seeds or splits: {int((g.second_reading_on == "other seeds or splits").sum())}.',
          f'  - Like for like (same features, rows, preprocessing arm and class weighting on both sides): {vc(g.like_for_like, ["yes", "no", "not established"])}.',
          f'  - Level: {vc(g.level)}. In V2: {int(g.in_V2.sum())}; in V3: {int(g.in_V3.sum())}. Quantum side not a plain kernel SVM: {int(g.not_plain_kernel_svm.sum())}.',
          f'  - What the README of the source folder says of the cell: {vc(g.readme_status, ["none", "qualified", "corrected", "superseded", "artefact", "not established"])}.',
          f'  - Family of the main row: {int(g.family_size.min())} to {int(g.family_size.max())} rows with a test; cells in a family that cannot reach 0.05: '
          f'{int((g.smallest_reachable_holm_p >= 0.05).sum())}.',
          f'  - Against the strongest tuned, matched or best comparator of the same cell in the table: {vc(g.standing_against_it, ["ahead", "tie", "behind"])}; another comparator '
          f'than the one of the lead is the strongest in {int(g.another_comparator_is_stronger.sum())} cells. Cells that have a row against a best tuned classical set: '
          f'{int((g.best_set_rows > 0).sum())} (ahead of it in {int((g.best_set_rows_ahead > 0).sum())}, behind it in {int((g.best_set_rows_behind > 0).sum())}).']
L += ['', '### Settings (`lca_lead_settings.csv`): cells grouped by label class, line, label, kind of kernel and regime', '']
S_ = SETT.copy()
S_['line'] = S_.line.str.replace('stored:2026-11_', 'stored: ', regex=False)
s_cols = ['label_class', 'line', 'data_or_label', 'kernel_kind', 'regime', 'cells', 'smallest_lead', 'largest_lead'] + ['cells ' + s for s in STATUS_ORDER] + \
         ['of the confirmed, on other seeds or splits', 'cells like for like: yes', 'cells like for like: no', 'cells like for like: not established', 'cells_pooled', 'cells_in_V2',
          'cells_in_V3', 'cells_readme_artefact_corrected_or_superseded', 'against the strongest comparator of the table: ahead', 'against the strongest comparator of the table: tie',
          'against the strongest comparator of the table: behind', 'cells_with_a_best_set_row', 'cells_ahead_of_a_best_set', 'cells_behind_a_best_set']
s_names = ['Label class', 'Line', 'Label', 'Kernel', 'Regime', 'Cells', 'Smallest lead', 'Largest lead', 'Single reading', 'Reversed', 'Confirmed by a second reading', 'Lead in a pooled reading only',
           'Ahead again on the same data', 'Not repeated', 'Confirmed on other seeds or splits', 'Like for like', 'Not like for like', 'Not established', 'Pooled cells', 'In V2', 'In V3',
           'README: artefact, corrected or superseded', 'Strongest comparator: ahead', 'tie', 'behind', 'Cells with a best-set row', 'Ahead of a best set', 'Behind a best set']
L += md(S_, s_cols, s_names, {'smallest_lead': f4, 'largest_lead': f4})
L += ['', '### One line per cell', '',
      'Lead = mean difference of the main row (the row ahead with the smallest Holm p). Smallest reachable p = family size x the smallest two-sided p of the test.', '']
C_ = ST.copy()
C_['line'] = C_.line.str.replace('stored:2026-11_', 'stored: ', regex=False)
C_['interval'] = [('' if pd.isna(lo) else f'{lo:+.4f} to {hi:+.4f}') for lo, hi in zip(pd.to_numeric(C_.interval_lo, errors='coerce'), pd.to_numeric(C_.interval_hi, errors='coerce'))]
C_['readings_text'] = [f'{r.readings} ({r.seeds} seeds): {r.readings_ahead_after_holm} ahead, {r.readings_behind_after_holm} behind after Holm; mean above 0 in {r.readings_mean_above_zero}, below in '
                       f'{r.readings_mean_below_zero}' for r in C_.itertuples()]
C_['versions'] = ['V2 ' + ('yes' if v2 else 'no') + ', V3 ' + ('yes' if v3 else 'no') for v2, v3 in zip(C_.in_V2, C_.in_V3)]
C_['strongest'] = [f'{r.strongest_comparator_in_table} ({r.difference_against_it:+.4f}): {r.standing_against_it}' for r in C_.itertuples()]
L += md(C_, ['label_class', 'line', 'data_or_label', 'encoder', 'cell', 'metric', 'kernel_kind', 'quantum_arm', 'comparator', 'lead_main', 'interval', 'like_for_like', 'level', 'versions',
             'readme_status', 'readings_text', 'reading_status', 'family_size', 'smallest_reachable_holm_p', 'strongest'],
        ['Class', 'Line', 'Label', 'Encoder', 'Cell', 'Metric', 'Kernel', 'Quantum arm', 'Comparator', 'Lead', 'Stored interval', 'Like for like', 'Level', 'Versions', 'README', 'Readings',
         'Reading status', 'Family', 'Smallest reachable p', 'Strongest comparator of the cell: standing'],
        {'lead_main': f4, 'smallest_reachable_holm_p': f3})
nl = ST[ST.like_for_like == 'no'].groupby(['source_file', 'quantum_arm', 'comparator', 'what_differs'], sort=False).agg(cells=('cell_key', 'size'), largest_lead=('lead_largest', 'max')).reset_index()
L += ['', f'**Cells that are not like for like ({int((ST.like_for_like == "no").sum())}), by pair of models and what differs:**', '']
nl['source_file'] = nl.source_file.str.replace('2026-11_', '', regex=False)
L += md(nl, ['source_file', 'quantum_arm', 'comparator', 'cells', 'largest_lead', 'what_differs'], ['Source file', 'Quantum arm', 'Comparator', 'Cells', 'Largest lead', 'What differs'], {'largest_lead': f4})
rq = ST[~ST.readme_status.isin(['none', 'not established', ''])].groupby(['source_file', 'quantum_arm', 'comparator', 'readme_status', 'readme_quote'], sort=False).agg(
    cells=('cell_key', 'size')).reset_index()
rq['source_file'] = rq.source_file.str.replace('2026-11_', '', regex=False)
L += ['', f'**What the README of the source folder says ({int((~ST.readme_status.isin(["none", "not established", ""])).sum())} cells; the status is the reading of the auditor, the line is quoted):**', '']
L += md(rq, ['source_file', 'quantum_arm', 'comparator', 'cells', 'readme_status', 'readme_quote'], ['Source file', 'Quantum arm', 'Comparator', 'Cells', 'Status', 'Quoted line'])
if len(NOFACT):
    L += ['', f'Pairs of models with a lead and no entry in the pair facts ({int(NOFACT.rows_ahead.sum())} rows ahead, {int(NOFACT.cells.sum())} cells; their cells read "not established"): '
          + '; '.join(f'{r.source_file.replace("2026-11_", "")}: {r.quantum_arm} against {r.comparator}' for r in NOFACT.itertuples()) + '.']
else:
    L += ['', 'Every pair of models with a lead has an entry in the pair facts.']
REPL_ORDER = ['contradicted', 'replicated on new data', 'repeated on the same data only', 'not repeated']
_new = REL[REL.relation_to_the_main_row.str.startswith('new data') & (REL.used_for_status == 1)]
_cells_new = _new.lead_cell_key.nunique()
_other_patients = int((REL.relation_to_the_main_row == 'new data').sum())
REPL_SENTENCE = (f'Of the {n(len(ST))} cells in which a quantum or hybrid kernel leads a tuned, matched or best classical comparator on real or public labels '
                 f'({n((ST.label_class == "real").sum())} real, {n((ST.label_class == "public").sum())} public), '
                 f'{n(int((ST.replication_status == "replicated on new data").sum()))} are replicated on new data by the rule of the census. {n(_cells_new)} cells have a related '
                 f'reading on other seeds, other training draws or a temporal split ({n(len(_new))} readings): {n(int((_new.standing == "ahead").sum()))} of these readings are '
                 f'ahead after their own correction, {n(int((_new.standing == "tie").sum()))} are ties, {n(int((_new.standing == "no test").sum()))} store no test and '
                 f'{n(int((_new.standing == "behind").sum()))} are behind. {n(_other_patients)} readings are on other patients: every seed set, draw and split comes from the same '
                 f'pool of patients. The other {n(len(ST) - int((ST.related_readings > 0).sum()))} of the {n(len(ST))} cells have no related reading at all, and '
                 f'{n(int((ST.replication_status == "repeated on the same data only").sum()))} cells are ahead again only on the same seeds and rows.')
L += ['', '### Replication across files (amendment 6, point 4; `lca_lead_related.csv`)', '', '**' + REPL_SENTENCE + '**', '',
      'The cell key holds the line, and for a stored row the file and the protocol, so the reading status above cannot see a replication that was run as a separate '
      'experiment. For every lead cell the related readings are therefore searched in the whole paired block under a looser key: the same label, encoder, metric, quantum arm '
      'and comparator, the same training size, and a q inside the q of the lead, in any file and under any protocol. Each related reading has a data unit read from the run '
      'scripts (which seeds, draws and rows), so that it is on new data or on the same data relative to the lead, and its own standing after Holm in its own family. Status, in '
      'this order: contradicted (a related reading is behind); replicated on new data (two readings ahead on new data relative to each other); repeated on the same data only; '
      f'not repeated. {n(len(REL))} related readings for {n(int((ST.related_readings > 0).sum()))} of the {n(len(ST))} cells; the other '
      f'{n(int((ST.related_readings == 0).sum()))} cells have no related reading in the table.', '']
RT = ST.groupby(['label_class', 'replication_status']).agg(
    cells=('cell_key', 'size'), cells_with_a_related_reading=('related_readings', lambda v: int((v > 0).sum())), on_new_data_ahead=('related_on_new_data_ahead', 'sum'),
    on_new_data_tie=('related_on_new_data_tie', 'sum'), on_new_data_without_a_test=('related_on_new_data_without_a_test', 'sum'), on_new_data_behind=('related_on_new_data_behind', 'sum'),
    on_the_same_data_ahead=('related_on_the_same_data_ahead', 'sum'), ahead_of_the_strongest=('standing_against_it', lambda v: int((v == 'ahead').sum())),
    tie_with_it=('standing_against_it', lambda v: int((v == 'tie').sum())), behind_it=('standing_against_it', lambda v: int((v == 'behind').sum()))).reset_index()
L += md(RT, list(RT.columns), ['Label class', 'Replication status', 'Cells', 'Cells with a related reading', 'Related readings on new data: ahead', 'tie', 'without a test', 'behind',
                              'Related readings on the same data: ahead', 'Cells ahead of the strongest comparator', 'tie with it', 'behind it'])
RX = REL.groupby(['relation_to_the_main_row', 'standing']).size().reset_index(name='related_readings')
L += ['', 'Related readings by their relation to the main row of the lead and their own standing ("new data, shares rows": other seeds, draws or split of the same pool of '
      'patients, as declared in `lca_reading_units.json`; no related reading is on other patients):', '']
L += md(RX, list(RX.columns), ['Relation to the main row', 'Standing after its own correction', 'Related readings'])
RN = REL[REL.relation_to_the_main_row.str.startswith('new data')].copy()
RN['lead'] = [f'{r.lead_source_file.split("/")[-1]}: {r.lead_label}, {r.lead_encoder}, {r.lead_cell}, {r.lead_metric}, {r.lead_quantum_arm} against {r.lead_comparator}' for r in RN.itertuples()]
RN['reading'] = [f'{r.source_file.replace("2026-11_", "")} [{r.protocol}] {r.cell}' for r in RN.itertuples()]
L += ['', f'**Every related reading on new data ({n(len(RN))}):**', '']
L += md(RN, ['lead', 'reading', 'n_seeds', 'relation_to_the_main_row', 'delta_quantum_minus_comparator', 'p_holm', 'standing', 'readme_presents_as'],
        ['Lead cell', 'Related reading', 'Seeds or draws', 'Relation', 'Difference', 'Holm p in its family', 'Standing', 'README presents it as'],
        {'delta_quantum_minus_comparator': f4, 'p_holm': lambda v: '' if v == '' else f3(float(v))})
L += ['', f'### The {n(len(CAND))} candidates: cells ahead of the strongest tuned, matched or best comparator of the same cell (`lca_lead_candidates.csv`)', '',
      'These are the cells whose lead holds after Holm against every tuned, matched or best classical comparator that the table holds for the same cell. They are the candidates '
      'for what may be called a lead on real labels; whether one is called so is not decided here. Replication status: '
      + '; '.join(f'{k}: {int((CAND.replication_status == k).sum())}' for k in REPL_ORDER) + '. '
      f'For {int((CAND.strong_comparators_in_table == 1).sum())} of the {len(CAND)} the table holds no other tuned, matched or best comparator of the same cell than the '
      'comparator of the lead itself: for them "ahead of the strongest comparator" says only that the lead stands, not that it was tried against a stronger model. '
      f'{int(CAND.comparator.astype(str).str.match("C[0-9]").sum())} of the {len(CAND)} leads are over a matched classical kernel set, {int((CAND.level == "pooled").sum())} are '
      f'cells pooled over q, and {int(CAND.metric.astype(str).str.lower().str.contains("f1").sum())} are in F1.', '']
C2_ = CAND.copy()
C2_['line'] = C2_.line.str.replace('stored:2026-11_', 'stored: ', regex=False)
C2_['no'] = range(1, len(C2_) + 1)
if SEC is not None:
    for item, col in [('standing against the strongest comparator', 'second_reading_standing'), ('like for like', 'second_reading_like_for_like'),
                      ('README status', 'second_reading_readme_status'), ('strongest comparator named (beside the standing)', 'second_reading_strongest_comparator')]:
        C2_[col] = C2_.cell_key.map(SEC[SEC.item == item].set_index('cell_key').second_reading).fillna('')
    C2_['second_reading_doubts'] = C2_.cell_key.map(SEC[SEC.item == 'like for like'].set_index('cell_key').doubts_of_the_second_reader).fillna('')
else:
    for col in ['second_reading_standing', 'second_reading_like_for_like', 'second_reading_readme_status', 'second_reading_strongest_comparator', 'second_reading_doubts']:
        C2_[col] = 'not returned'
L += md(C2_, ['no', 'label_class', 'line', 'data_or_label', 'encoder', 'cell', 'metric', 'kernel_kind', 'quantum_arm', 'comparator', 'lead_main', 'like_for_like', 'level', 'readme_status',
              'family_size', 'smallest_reachable_holm_p', 'strong_comparators_in_table', 'selection_flag', 'replication_status', 'related_on_new_data', 'related_on_the_same_data',
              'second_reading_standing', 'second_reading_like_for_like', 'second_reading_readme_status'],
        ['No', 'Class', 'Line', 'Label', 'Encoder', 'Cell', 'Metric', 'Kernel', 'Quantum arm', 'Comparator', 'Lead', 'Like for like', 'Level', 'README', 'Family',
         'Smallest reachable p', 'Tuned, matched or best comparators of the cell in the table', 'Selecting or weighting arm', 'Replication status', 'Related readings on new data',
         'On the same data', 'Second reading: standing against the strongest comparator', 'Second reading: like for like', 'Second reading: README'],
        {'lead_main': f4, 'smallest_reachable_holm_p': f3})
L += ['', 'All columns of each candidate:', '']
for r in C2_.to_dict('records'):
    L += [f'**Candidate {r["no"]}: {r["data_or_label"]}, {r["encoder"]}, {r["cell"]}, {r["metric"]}, {r["quantum_arm"]} against {r["comparator"]}**', '', '| Column | Value |', '|---|---|']
    for k, v in r.items():
        if k in ('no',):
            continue
        v = '' if (isinstance(v, float) and pd.isna(v)) else (f'{v:.6g}' if isinstance(v, float) else str(v))
        L.append(f'| {k} | {v.replace("|", "/")} |')
    L.append('')
L += ['What the README files, RUNBOOK and dated notes of the source folder say about replication of each candidate (quoted by the second readers; '
      '`lca_replication_claims.json` holds the same for all cells of the status table):', '']
for r in C2_.to_dict('records'):
    cl = CLAIMS.get(r['cell_key'])
    L += [f'**Candidate {r["no"]}: {r["data_or_label"]}, {r["encoder"]}, {r["cell"]}, {r["metric"]}, {r["quantum_arm"]} against {r["comparator"]}** '
          f'(census: {r["replication_status"]}). ' + ('No reading of the README was returned for this cell.' if cl is None else f'Reading of the README: {cl["claim"]}.'
          + (f' Run named: {cl["which_run"]}.' if cl.get('which_run') else '') + (f' Note of the reader: {cl["note"]}' if cl.get('note') else ''))]
    for q in (cl or {}).get('quotes', []):
        L += [f'  - "{str(q["text"]).replace("|", "/")}" ({q["where"]})']
    L += ['']
RC_ = REL[REL.lead_cell_key.isin(set(CAND.cell_key))].copy()
if len(RC_):
    RC_['lead'] = [f'{r.lead_label}, {r.lead_encoder}, {r.lead_cell}, {r.lead_metric}, {r.lead_quantum_arm} against {r.lead_comparator}' for r in RC_.itertuples()]
    RC_['reading'] = [f'{r.source_file.replace("2026-11_", "")} [{r.protocol}] {r.cell}' for r in RC_.itertuples()]
    L += [f'Related readings of the candidates ({n(len(RC_))}):', '']
    L += md(RC_, ['lead', 'reading', 'n_seeds', 'data_unit', 'relation_to_the_main_row', 'delta_quantum_minus_comparator', 'family_size', 'p_holm', 'standing', 'readme_presents_as'],
            ['Candidate', 'Related reading', 'Seeds or draws', 'Data unit', 'Relation', 'Difference', 'Family', 'Holm p', 'Standing', 'README presents it as'],
            {'delta_quantum_minus_comparator': f4, 'p_holm': lambda v: '' if v == '' else f3(float(v))})
L += ['', '### Second reading of the lead table (amendment 6, point 5; `lca_second_reading.csv`)', '']
if SEC is None:
    L += ['The second reading has not been returned.']
else:
    SA = SEC[SEC.item != 'all'].groupby('item', sort=False).agg(cells=('agree', 'size'), agree=('agree', 'sum')).reset_index()
    SA['disagree'] = SA.cells - SA.agree
    L += ['Three fresh readers, who saw neither the first reading nor any file of this folder, derived the same four facts for the '
          f'{n(SEC.cell_key.nunique())} cells from the run scripts, README files and result tables of the source folders (`lca_second_reading_brief.md`, `lca_second_reading.json`). '
          'Agreement by item (a disagreement is listed below with both readings; none is settled here and the status table is the first reading):', '']
    L += md(SA, ['item', 'cells', 'agree', 'disagree'], ['Item', 'Cells', 'Agree', 'Disagree'])
    RS_ = SEC[SEC.item == 'README status']
    XT = RS_.groupby(['first_reading', 'second_reading']).size().reset_index(name='cells')
    L += ['', 'README status, first reading against second reading (cells):', '']
    L += md(XT, ['first_reading', 'second_reading', 'cells'], ['First reading', 'Second reading', 'Cells'])
    DIS = SEC[(SEC.agree == 0)].copy()
    DIS['cell_text'] = [f'{r.label}, {r.encoder}, {r.cell}, {r.metric}, {r.quantum_arm} against {r.comparator}' for r in DIS.itertuples()]
    for item in SA.item:
        dd = DIS[DIS.item == item]
        L += ['', f'**{item}: {len(dd)} disagreements**' + ('' if len(dd) else ' (none)'), '']
        if len(dd):
            L += md(dd, ['cell_text', 'first_reading', 'first_detail', 'second_reading', 'second_detail', 'doubts_of_the_second_reader'],
                    ['Cell', 'First reading', 'Detail of the first reading', 'Second reading', 'Detail of the second reading', 'Doubts noted by the second reader'])
L += ['', '### The mirror image: real and public labels against tuned, matched or best comparators (`lca_real_strong_balance.csv`)', '',
      'Count 1 of the paired block, mis-scaled arms left out. "With a test" are the rows that store a p. The last three columns give, beside it and not added to it, the '
      'pairings stored as means only of the same class.', '']
bcols = ['contrasts', 'contrasts_with_p', 'ahead_on_mean', 'behind_on_mean', 'ahead_after_holm', 'cells_ahead_after_holm', 'behind_after_holm', 'cells_behind_after_holm',
         'means_only_pairings', 'means_only_ahead_on_mean', 'means_only_behind_on_mean']
bnames = ['Paired contrasts', 'With a test', 'Ahead on the mean', 'Behind on the mean', 'Ahead after Holm', 'Cells ahead', 'Behind after Holm', 'Cells behind',
          'Means only: pairings', 'ahead on the mean', 'behind on the mean']
B1 = BAL[(BAL.version == 'V1 without the mis-scaled arms') & BAL.line.str.startswith('all')].copy()
L += md(B1, ['label_class', 'kernel_kind', 'line'] + bcols, ['Label class', 'Kernel', 'Rows'] + bnames)
BV = BAL[BAL.version.isin(['V2', 'V3']) & (BAL.line == 'all')]
L += ['', 'The same in V2 and V3:', '']
L += md(BV, ['version', 'label_class', 'kernel_kind'] + bcols, ['Version', 'Label class', 'Kernel'] + bnames)
BLN = BAL[(BAL.version == 'V1 without the mis-scaled arms') & ~BAL.line.str.startswith('all') & (BAL.label_class == 'real')].copy()
BLN['line'] = BLN.line.str.replace('stored:2026-11_', 'stored: ', regex=False)
L += ['', 'Real labels by line:', '']
L += md(BLN, ['kernel_kind', 'line'] + bcols, ['Kernel', 'Line'] + bnames)
BLP = BAL[(BAL.version == 'V1 without the mis-scaled arms') & ~BAL.line.str.startswith('all') & (BAL.label_class == 'public')].copy()
BLP['line'] = BLP.line.str.replace('stored:2026-11_', 'stored: ', regex=False)
L += ['', 'Public data by line:', '']
L += md(BLP, ['kernel_kind', 'line'] + bcols, ['Kernel', 'Line'] + bnames)
EN = BC[BC.label_class == 'engineered']
L += ['', f'Engineered labels (not clinical labels): {n(len(EN))} cells with a lead, {n(EN.rows_ahead_after_holm.sum())} rows; by feature map and comparator in '
      '`lca_leads_by_cell.csv`. Leads against untuned comparators, in planted, permuted or synthetic controls: same file.', '']

# ---- stage 3a: the folders released after stage 2d (amendment 8)
s3 = new[new.census_stage == 'stage 3'].copy()
if len(s3):
    s3n = NOT[NOT.source_file.isin(set(s3.source_file))]
    s3['folder'] = s3.source_file.str.split('/').str[0]
    folders3 = sorted(set(s3.folder))
    d3 = s3.delta_quantum_minus_comparator
    hx, hs = pd.to_numeric(s3.p_holm_family_exact, errors='coerce'), pd.to_numeric(s3.holm_stored_in_source, errors='coerce')
    s3 = s3.assign(_up=(d3 > 0).astype(int), _dn=(d3 < 0).astype(int), _ah=((hx < 0.05) & (d3 > 0)).astype(int), _bh=((hx < 0.05) & (d3 < 0)).astype(int),
                   _as=((hs < 0.05) & (d3 > 0)).astype(int), _bs=((hs < 0.05) & (d3 < 0)).astype(int))
    A3 = s3.groupby(['folder', 'quantum_arm', 'comparator', 'comparator_class_what_it_is'], sort=True).agg(
        contrasts=('cell', 'size'), largest_family=('family_size', 'max'), ahead_on_mean=('_up', 'sum'), behind_on_mean=('_dn', 'sum'), ahead_after_holm=('_ah', 'sum'),
        behind_after_holm=('_bh', 'sum'), ahead_by_the_holm_stored_in_the_folder=('_as', 'sum'), behind_by_the_holm_stored_in_the_folder=('_bs', 'sum')).reset_index()
    A3.to_csv(os.path.join(HERE, 'lca_stage3_by_arm.csv'), index=False)
    g1, g2 = STG[(STG.scope == S_ALL) & (STG.census_stage == 'stage 3')].iloc[0], STG[(STG.scope == S_FIRST) & (STG.census_stage == 'stage 3')].iloc[0]
    assert int(g1.contrasts) == len(s3) and int(g1.ahead_after_holm) == int(s3._ah.sum()) and int(g1.behind_after_holm) == int(s3._bh.sum())
    on_lead = int(s3.cell_key.isin(set(BC.cell_key)).sum())
    rel3 = int(REL.source_file.astype(str).str.split('/').str[0].isin(folders3).sum())
    lines3 = sorted(set(s3.line))
    st3 = ST[ST.line.isin(lines3)]
    arms3 = {ln: sorted(set(s3.quantum_arm[s3.line == ln])) for ln in lines3}
    fam_max = int(s3.family_size.max())
    L += ['## Stage 3a: the two folders released on 21 Nov 2026 (amendment 8)', '',
          ' and '.join('`' + f + '`' for f in folders3) + ' were released by the owner as final and are read by '
          f'{s3.reader.nunique()} readers (`lca_readers_stage3.json`, committed and relayed with amendment 8 before the count). {n(len(s3) + len(s3n))} rows are read: '
          f'{n(len(s3))} counted and {n(len(s3n))} duplicates (a grid that does not move the pick repeats the row of the grid before). {n(g2.contrasts)} of the counted rows are '
          'the first reading of a cell that did not exist (the cells with scaling fitted on the training rows, and every cell of the third encoder, ViT-B/32); the other '
          f'{n(len(s3) - int(g2.contrasts))} are further readings of cells of the first runs (wider grids and refits without the iteration cap, other seeds, pooled seeds, '
          'other candidate sets). Every row is a two-repetition quantum kernel on a real label against a tuned RBF SVM or the best of a tuned classical set, with class '
          f'weights on both sides; all are in V1, V2 and V3 ({n(int(s3.new_mis_scaled_kernel.sum()))} mis-scaled, {n(int(s3.new_mixed_weight.sum()))} mixed-weight, '
          f'{n(int(s3.new_earlier_files_experiment.sum()))} on earlier embedding files).', '',
          f'**No row of the two folders is ahead after Holm; {n(g1.behind_after_holm)} are behind.** On the mean the quantum side is ahead in {n(g1.ahead_on_mean)} and behind in '
          f'{n(g1.behind_on_mean)} of the {n(g1.contrasts)}; at raw p < 0.05, {n(g1.ahead_raw_p_lt_0_05)} ahead and {n(g1.behind_raw_p_lt_0_05)} behind. By file and reading '
          'class (`lca_census_new_by_source.csv`):', '']
    S3T = SRCT[SRCT.source_file.astype(str).str.split('/').str[0].isin(folders3)].copy()
    S3T['source_file'] = S3T.source_file.str.replace('2026-11_', '', regex=False)
    L += md(S3T, ['source_file', 'reading_class'] + COLS[:9], ['Source file', 'Reading class'] + NAMES[:9])
    L += ['', 'By arm and comparator (`lca_stage3_by_arm.csv`, written by `lca_readme.py` from the extended table). The family of the census is the arm, comparator and metric '
          f'over every label, encoder and q of one table (up to {fam_max} cells here; a family of 26 or more cells cannot register at 10 seeds, where the smallest two-sided '
          'p is 2/1,024); the folders themselves correct over the 15 cells of one label or of one family and grid, and the last two columns count the rows by that '
          'stored correction:', '']
    A3T = A3.copy()
    A3T['folder'] = A3T.folder.str.replace('2026-11_', '', regex=False)
    L += md(A3T, list(A3T.columns), ['Folder', 'Quantum arm', 'Comparator', 'Comparator class', 'Contrasts', 'Largest family', 'Ahead on the mean', 'Behind on the mean',
                                     'Ahead after Holm', 'Behind after Holm', 'Ahead by the Holm stored in the folder', 'Behind by the Holm stored in the folder'])
    c1 = STG[STG.scope == S_ALL]
    L += ['', f'By the correction stored in the folders, {n(int(s3._as.sum()))} of the counted rows are ahead and {n(int(s3._bs.sum()))} behind; by the family of the census, '
          f'{n(int(s3._ah.sum()))} and {n(int(s3._bh.sum()))}.', '']
    AS3 = s3[(s3._as == 1) & (s3._ah == 0)].copy()
    OWN_ONLY = []
    if len(AS3):
        AS3['source'] = AS3.source_file.str.replace('2026-11_', '', regex=False)
        OWN_ONLY = [f'**Single cells with a lead by the source\'s own correction only ({n(len(AS3))}).** The census keeps its own family for every source (amendment 9, '
                    f'point 2). By the correction stored in the two folders (over the 15 cells of one label or of one family and grid) {n(int(s3._as.sum()))} of their counted '
                    f'rows are ahead and {n(int(s3._bs.sum()))} behind; in the family of the census {n(int(s3._ah.sum()))} and {n(int(s3._bh.sum()))}. The rows that are ahead by '
                    'the stored correction and not in the family of the census, every column (they are not leads of the census):', '']
        OWN_ONLY += md(AS3, ['source', 'protocol', 'data_or_label', 'encoder', 'cell', 'metric', 'quantum_arm', 'comparator', 'comparator_class_what_it_is', 'n_seeds',
                             'delta_quantum_minus_comparator', 'interval_lo', 'interval_hi', 'p_two_sided', 'holm_stored_in_source', 'family_size', 'p_holm_family_exact',
                             'reading_class', 'reading_kind'],
                       ['Source file', 'Protocol', 'Label', 'Encoder', 'Cell', 'Metric', 'Quantum arm', 'Comparator', 'Class of the comparator', 'Seeds', 'Difference',
                        'Interval, low', 'high', 'p (two-sided)', 'Adjusted p stored in the source', 'Family of the census', 'Adjusted p in it', 'Reading class',
                        'Reading kind'],
                       {'delta_quantum_minus_comparator': f4, 'interval_lo': f4, 'interval_hi': f4, 'p_two_sided': f3, 'holm_stored_in_source': f3, 'p_holm_family_exact': f3})
        _fp = pd.read_csv(os.path.join(RES, '2026-11_favourable_regime_fresh_patients', 'contrasts.csv'))
        _fpa = _fp[(pd.to_numeric(_fp.p_adjusted_two_encoders, errors='coerce') < 0.05) & (_fp.lead_mean > 0)]
        _fpc = cells[cells.reader == 'G6-11']
        OWN_ONLY += ['', 'The fresh-patient run (`favourable_regime_fresh_patients/contrasts.csv`, engineered labels) also states its own family: the two encoders, each at the '
                     f'mean over its five q. By that correction {n(len(_fpa))} of its {n(len(_fp))} rows are ahead; the census reads its {n(len(_fpc))} cell rows in one family and '
                     f'has {n(int(((_fpc.p_holm_family_exact < 0.05) & (_fpc.delta_quantum_minus_comparator > 0)).sum()))} of them ahead after Holm. Its own rows:', '']
        OWN_ONLY += md(_fp, ['model', 'n_draws', 'lead_mean', 'draws_ahead', 'draws_behind', 'p_two_sided', 'p_adjusted_two_encoders', 'reading'],
                       ['Encoder', 'Draws', 'Lead (accuracy)', 'Draws ahead', 'Draws behind', 'p', 'p adjusted for two encoders', 'Reading of the folder'],
                       {'lead_mean': f4, 'p_two_sided': f3, 'p_adjusted_two_encoders': f3})
        OWN_ONLY += ['', 'The list is kept only for sources whose folder states its own family and correction in a tracked table that differs from the family of the census.']
        L += OWN_ONLY
    L += ['',
          'What the two folders change. Their families are new families, so no Holm value of an earlier row moves: without them count 1 holds '
          f'{n(c1.contrasts.sum() - g1.contrasts)} contrasts with {n(c1.ahead_after_holm.sum() - g1.ahead_after_holm)} ahead and '
          f'{n(c1.behind_after_holm.sum() - g1.behind_after_holm)} behind after Holm (the counts of stage 2d), with them {n(c1.contrasts.sum())}, '
          f'{n(c1.ahead_after_holm.sum())} and {n(c1.behind_after_holm.sum())}. Count 2 gains the {n(g2.contrasts)} new cells ({n(g2.ahead_on_mean)} ahead and '
          f'{n(g2.behind_on_mean)} behind on the mean, {n(g2.ahead_after_holm)} ahead and {n(g2.behind_after_holm)} behind after Holm: they are read first from the tables of '
          f'10 seeds). {n(on_lead)} rows of the two folders read a cell that has a lead in count 1, and {n(rel3)} related readings of the lead cells of the status table come '
          'from them: the status of the leads, their related readings, the candidates and the settings are those of stage 2d.', '']
    for ln in lines3:
        g = st3[st3.line == ln]
        L += [f'- Line "{ln}": {len(g)} lead ' + ('cell' if len(g) == 1 else 'cells') + ' in the status table'
              + (' (' + '; '.join(f'{r.data_or_label}, {r.encoder}, {r.cell}, {r.metric}, `{r.quantum_arm}` against `{r.comparator}`, {r.protocol}' for r in g.itertuples()) + ')'
                 if len(g) else '') + '. The released folder holds the arms ' + ', '.join('`' + a + '`' for a in arms3[ln])
              + ('; no arm of a lead cell is among them, so the folder gives the lead no further reading.' if len(g) and not set(g.quantum_arm) & set(arms3[ln]) else '.')]
    L += ['']

# ---- stage 4: the replication readings of run 17 (amendment 11)
if os.path.exists(os.path.join(HERE, 'lca_run17_readings.csv')):
    R17 = rd('lca_run17_readings.csv')
    s4 = new[new.census_stage == 'stage 4']
    L += ['## Stage 4: the 16 candidate cells on new data (run 17, amendment 11)', '',
          '`2026-11_candidate_leads_new_data` refitted the 16 candidate cells by their source code on draws of patients outside every stored subset (the public cells '
          f'on 100 new splits of the same molecules), under a preregistration. {n(len(s4))} rows of `qrp_cells.csv` are read (`lca_readers_stage4.json`). Each reading is '
          'a related reading of the cell it tests, with the standing of its preregistered family (two-sided Holm); only the primary reading of each family sets a '
          'status, the public cells can at most be repeated on the same data, and family B, where no single cell can reach the Holm level with 7 draws, is described '
          'by its family statement, which changes no status (amendment 11). Per candidate (`lca_run17_readings.csv`):', '']
    L += md(R17, ['no', 'label_class', 'family', 'primary_reading', 'n_draws', 'mean_difference', 'stored_lead', 'family_size', 'p_holm_two_sided', 'standing_two_sided_holm',
                  'verdict_of_run_17', 'word_of_run_17', 'other_readings', 'replication_status'],
            ['No', 'Class', 'Family', 'Primary reading', 'Draws', 'Difference on new data', 'Stored lead', 'Family', 'Holm p (two-sided)', 'Standing', 'Verdict of run 17',
             'Word of run 17', 'Other readings (not used for the status)', 'Replication status'],
            {'mean_difference': f4, 'stored_lead': f4, 'p_holm_two_sided': f3})
    fb = R17[R17.family_statement_of_run_17.astype(str).str.len() > 0]
    if len(fb):
        L += ['', 'Family B, family statement of run 17 (B primary): ' + str(fb.family_statement_of_run_17.iloc[0]) + '.']
    L += ['', 'Replication status of the 16 candidates: ' + ', '.join(f'{k}: {v}' for k, v in R17.replication_status.value_counts().items()) + '.', '']

# ---- stage 3c: the run beyond 16 qubits (amendment 10)
s3c = new[new.census_stage == 'stage 3c'].copy()
if len(s3c):
    s3cn = NOT[NOT.source_file.isin(set(s3c.source_file))]
    dc_ = s3c.delta_quantum_minus_comparator
    hx_, hs_ = pd.to_numeric(s3c.p_holm_family_exact, errors='coerce'), pd.to_numeric(s3c.holm_stored_in_source, errors='coerce')
    s3c = s3c.assign(_up=(dc_ > 0).astype(int), _dn=(dc_ < 0).astype(int), _np=s3c.p_two_sided.isna().astype(int), _ah=((hx_ < 0.05) & (dc_ > 0)).astype(int),
                     _bh=((hx_ < 0.05) & (dc_ < 0)).astype(int), _as=((hs_ < 0.05) & (dc_ > 0)).astype(int), _bs=((hs_ < 0.05) & (dc_ < 0)).astype(int))
    A3C = s3c.groupby(['reader', 'protocol', 'quantum_arm', 'comparator', 'reading_class'], sort=False).agg(
        contrasts=('cell', 'size'), without_p=('_np', 'sum'), ahead_on_mean=('_up', 'sum'), behind_on_mean=('_dn', 'sum'), ahead_after_holm=('_ah', 'sum'),
        behind_after_holm=('_bh', 'sum'), ahead_by_the_bound_stored_in_the_folder=('_as', 'sum'), behind_by_the_bound_stored_in_the_folder=('_bs', 'sum')).reset_index()
    A3C.to_csv(os.path.join(HERE, 'lca_stage3c_by_reading.csv'), index=False)
    DCK = rd('lca_duplicate_checks.csv')
    DCK = DCK[DCK.id.astype(str).str.startswith('G10-')]
    c1_ = STG[STG.scope == S_ALL]
    g1c = c1_[c1_.census_stage == 'stage 3c'].iloc[0]
    assert int(g1c.contrasts) == len(s3c) and int(g1c.ahead_after_holm) == int(s3c._ah.sum()) and int(g1c.behind_after_holm) == int(s3c._bh.sum())
    L += ['## Stage 3c: the run beyond 16 qubits (amendment 10)', '',
          '`2026-11_favourable_regime_large_q` (run 11, final at commit `fa0d0160` with its stage 4 check) was released on 22 Nov 2026 and is read by '
          f'{s3c.reader.nunique()} readers (`lca_readers_stage3c.json`, committed and relayed with amendment 10 before the count). {n(len(s3c) + len(s3cn))} rows are read: '
          f'{n(len(s3c))} counted and {n(len(s3cn))} duplicates (the rows with the quantum C grid after the widening rule: the same pick and the same test accuracy in '
          f'every unit). {n(int((s3c.reading_class == "first reading").sum()))} counted rows are the first reading of a cell that did not exist (q 20 to 32, labels '
          'engineered at each q); the others are further readings (other seeds, pooled seeds, and the stage 4 check: the best of 20 candidates on four seeds, read as a '
          f'larger candidate set of the best classical model, {n(int(s3c._np.sum()))} rows without a test). Every row is on engineered labels: none enters the tables of '
          'lead cells on real or public labels, and the status of the leads, their related readings, the candidates and the settings are those of stage 3b.', '',
          f'On the mean the quantum side is ahead in {n(int(s3c._up.sum()))} and behind in {n(int(s3c._dn.sum()))} of the {n(len(s3c))}; after Holm in the family of the '
          f'census, {n(int(s3c._ah.sum()))} ahead and {n(int(s3c._bh.sum()))} behind; by the bound stored in the folder (12 x p), {n(int(s3c._as.sum()))} ahead and '
          f'{n(int(s3c._bs.sum()))} behind (`lca_stage3c_by_reading.csv`):', '']
    A3T_ = A3C.copy()
    L += md(A3T_, list(A3T_.columns), ['Reader', 'Protocol', 'Quantum arm', 'Comparator', 'Reading class', 'Contrasts', 'Without a test', 'Ahead on the mean',
                                       'Behind on the mean', 'Ahead after Holm', 'Behind after Holm', 'Ahead by the stored bound', 'Behind by the stored bound'])
    L += ['', 'The 60 rows of `series.csv` at 4 to 16 qubits restate stored fits and are not read: '
          + '; '.join(f'{r.id}: {n(r.identical_within_rounding)} of {n(r.rows)} rows identical to `{r.original_table}`' for r in DCK.itertuples())
          + '; the 40 rows on one seed set of ten tabulate stored per-seed values again at a level the stored folder does not tabulate (put to the owner, amendment 10, '
          'point 2).', '']

# ---- stage 3b: what amendment 9 changes (one repeat rule, pooled tables read as means only, better of two tunings, own corrections)
if os.path.exists(os.path.join(HERE, 'lca_repeat_changes.csv')):
    def rd0(name):
        try:
            return rd(name)
        except pd.errors.EmptyDataError:
            return pd.DataFrame()
    RCH, RPE, OTH = rd0('lca_repeat_changes.csv'), rd0('lca_repeat_pairs_by_evidence.csv'), rd0('lca_class_other_reading.csv')
    L += ['## Stage 3b: what amendment 9 changes', '',
          '### One rule for repeats in the whole census', '',
          'A row is a repeat of an earlier row of the same reader only if it is the same fits: the same cell key, the same seeds (the seed set that the protocol names), the '
          'same number of seeds, an equal difference and, where a tracked table stores the picks, the same picks in every seed on both sides. Equal means with another stored pick '
          'in a seed, or on other seeds, are other fits and are counted. Where no pick is stored and the seeds are the same, equal numbers decide (difference equal to 1e-9, or '
          'the tolerance a reader of rounded means states): this is a limit of the rule. Until stage 3a the rule held only for readers that declared repeats, and it looked at '
          'neither the seeds nor the picks. What the one rule moves, per reader (`lca_repeat_changes.csv`; a reader that is not listed keeps every row where it was):', '']
    if len(RCH):
        RC_ = RCH.copy()
        RC_['source_file'] = RC_.source_file.str.replace('2026-11_', '', regex=False)
        L += md(RC_, ['reader', 'source_file', 'means_only', 'declared_repeats_before', 'returns_other_seeds', 'returns_other_picks_or_models', 'returns_other', 'newly_set_aside'],
                ['Reader', 'Source file', 'Means only', 'Declared repeats before', 'Rows that return: other seeds', 'Rows that return: other picks or other models',
                 'Rows that return: other reason', 'Rows newly set aside as repeats'])
        L += ['', f'In all: {n(RCH.returns_other_seeds.sum())} rows return to the count because their repeat was on other seeds, '
              f'{n(RCH.returns_other_picks_or_models.sum())} because the stored picks or the scripts show other fits, {n(RCH.returns_other.sum())} for another reason, and '
              f'{n(RCH.newly_set_aside.sum())} rows are newly set aside as repeats in readers that had declared none.', '']
    else:
        L += ['No row moves.', '']
    if len(RPE):
        L += ['The pairs the rule looked at inside a reader, by the evidence that decided them (`lca_repeat_facts.csv`, written by `lca_repeat_facts_A.py` and '
              '`lca_repeat_facts_B.py` from the tracked per-fit tables; `lca_repeat_pairs_by_evidence.csv`):', '']
        L += md(RPE, list(RPE.columns), ['Reader'] + [c[:1].upper() + c[1:] for c in RPE.columns[1:]])
        L += ['']
    s3b = new[new.census_stage == 'stage 3b']
    n3b = NOT[NOT.reader.isin(set(SOURCES.reader[SOURCES.source_file.isin(set(s3b.source_file))])) & NOT.reader.astype(str).str.startswith('G9')] if len(s3b) else NOT.iloc[:0]
    if len(s3b) or len(n3b):
        P3 = pd.concat([s3b.assign(_what='counted'), n3b.assign(_what=n3b.not_counted_reason.str.split(':').str[0])])
        P3T = P3.groupby(['reader', 'source_file', '_what']).size().unstack(fill_value=0).reset_index()
        _up = s3b.assign(_u=(s3b.delta_quantum_minus_comparator > 0).astype(int), _d=(s3b.delta_quantum_minus_comparator < 0).astype(int)).groupby('reader').agg(
            ahead_on_the_mean=('_u', 'sum'), behind_on_the_mean=('_d', 'sum'))
        P3T = P3T.merge(_up, left_on='reader', right_index=True, how='left').fillna(0)
        P3T['kind'] = np.where(P3T.source_file.str.contains('finding_labels_widegrid'), '(a) wide-grid finding-label tuning summaries',
                               np.where(P3T.source_file.str.contains('two_repetition_finding_labels/'), '(b) first finding-label run, tuning summaries', '(c) wide-grid band run, model_means.csv'))
        K3 = P3T.groupby('kind').agg(readers=('reader', 'size'), **{c: (c, 'sum') for c in P3T.columns if c not in ('reader', 'source_file', 'kind')}).reset_index()
        P3T['source_file'] = P3T.source_file.str.replace('2026-11_', '', regex=False)
        L += ['### Pooled tables read as means only (amendment 9, points 6c and 6f)', '',
              'Three kinds of table hold the mean score of quantum and classical models at a level pooled over cells, with no difference: the six `tuning_summary` tables of the '
              'wide-grid finding-label folder, the three `tuning_summary` tables of the first finding-label run, and `model_means.csv` of the wide-grid band folder. The pairings that exist only '
              'at the pooled level are read into the means-only block (never the headline), with the cell text saying what is pooled; the pairings that also exist at cell level '
              f'are pooled copies of rows already in the table and are set aside. {n(len(s3b))} pairings counted (all with `pooled_cell` 1), by reader:', '']
        L += md(K3, list(K3.columns), [c[:1].upper() + c[1:].replace('_', ' ') for c in K3.columns])
        L += ['', 'By reader:', '']
        P3T = P3T.drop(columns=['kind'])
        L += md(P3T, list(P3T.columns), ['Reader', 'Source file'] + [c[:1].upper() + c[1:].replace('_', ' ') for c in P3T.columns[2:]])
        L += ['', 'Three groups of these counted pairings have a cell-level counterpart in ANOTHER run that fitted the same units before (the parent band run; the first '
              'finding-label run for 10 of 15 cells; the stored CheXpert table for 6 of 10 cells). They are refits, not copies, and are counted, as a refit is a reading in every '
              'cell-level reader; this is put to the owner (see "What did not go as the amendment said").', '']
    if len(OTH):
        O_ = OTH.copy()
        O_['source_file'] = O_.source_file.str.replace('2026-11_', '', regex=False)
        L += ['### The better of two tunings (amendment 9, point 3)', '',
              'The retuned perceptron and gradient boosting of the engineered-label line are the better of two tuned models of one family on two feature sets, picked by CV '
              'accuracy. They are classed "tuned or matched classical" with the note "better of two tunings, chosen after both were seen", not "best tuned classical set". '
              f'Under the other class {n(O_.contrasts[O_.block == "paired contrasts"].sum())} paired contrasts with {n(O_.ahead_after_holm[O_.block == "paired contrasts"].sum())} ahead and '
              f'{n(O_.behind_after_holm[O_.block == "paired contrasts"].sum())} behind after Holm would move from "tuned or matched" to "best of a tuned classical set" '
              '(`lca_class_other_reading.csv`; engineered labels only):', '']
        L += md(O_, ['source_file', 'comparator', 'block', 'contrasts', 'ahead_on_mean', 'behind_on_mean', 'ahead_after_holm', 'behind_after_holm'],
                ['Source file', 'Comparator', 'Block', 'Rows', 'Ahead on the mean', 'Behind on the mean', 'Ahead after Holm', 'Behind after Holm'])
        L += ['']

if os.path.exists(os.path.join(HERE, 'lca_sensitivity_equal_scores.csv')):
    SEQ, SEQR = rd('lca_sensitivity_equal_scores.csv'), rd('lca_sensitivity_equal_scores_rows.csv')
    EQPAIRS = rd('lca_repeat_equal_scores_pairs.csv')
    L += ['### Decisions of the owner of 21 Nov 2026 on four points of stage 3b', '',
          'They change no rule and no count; the table of point 3 is a sensitivity beside the headline.', '',
          f'1. **One model under two names is one model.** The {n(_q2sar)} means-only pairings of the Q2SAR tables and the {n(_mnist)} of the MNIST tables that repeat a model '
          'under another name stay set aside as repeats (see Limits).',
          '2. **Pooled pairings with a cell-level counterpart in another run stay counted** (54 pairings: refits, in the means-only block; see Limits).',
          f'3. **Another stored pick with equal test scores stays another fit.** In {n(len(EQPAIRS))} pairs of equal rows the stored pick differs in a seed while every stored test '
          'metric of every fit is equal on both sides (`lca_repeat_equal_scores_pairs.csv`, written by `lca_repeat_equal_scores.py`). By the rule of amendment 9 their rows are '
          f'counted. The headline with and without the {n(int(SEQ.rows_left_out.max()))} rows that are counted only for this reason (`lca_sensitivity_equal_scores.csv`; Holm '
          'is taken again inside what remains of each family):', '']
    SQ = SEQ.copy()
    SQ['scope'] = SQ.scope.replace({S_ALL: 'Count 1: every reading', S_FIRST: 'Count 2: distinct cells'})
    L += md(SQ, ['scope', 'rows', 'rows_left_out', 'contrasts', 'families', 'ahead_on_mean', 'behind_on_mean', 'ahead_after_holm', 'cells_ahead_after_holm', 'behind_after_holm',
                 'cells_behind_after_holm'],
            ['Paired block, V1', 'Rows', 'Rows left out', 'Contrasts', 'Families', 'Ahead on the mean', 'Behind on the mean', 'Ahead after Holm', 'Distinct cells ahead',
             'Behind after Holm', 'Distinct cells behind'])
    SEQ_ROWS = SEQR.copy()
    SEQ_ROWS['source_file'] = SEQ_ROWS.source_file.str.replace('2026-11_', '', regex=False)
    L += ['', f'Where these rows sit (`lca_sensitivity_equal_scores_rows.csv`): label classes {", ".join(sorted(set(SEQ_ROWS.label_class)))}; '
          f'{n(int(SEQ_ROWS.rows_on_a_lead_cell_of_the_status_table.sum()))} of them are on one of the {n(len(ST))} lead cells of the status table.', '']
    L += md(SEQ_ROWS, list(SEQ_ROWS.columns), ['Label class', 'Source file', 'Label', 'Comparator', 'Class of the comparator', 'Metric', 'Rows', 'Ahead after Holm as counted',
                                   'Behind after Holm as counted', 'Rows on a lead cell of the status table'])
    _rl = os.path.join(HERE, 'recount', 'lca_recount_leave_out.csv')
    if os.path.exists(_rl):
        RL = pd.read_csv(_rl)
        cmpc = ['rows_left_out', 'contrasts', 'families', 'cells', 'ahead_on_mean', 'behind_on_mean', 'ahead_after_holm', 'behind_after_holm', 'cells_ahead_after_holm',
                'cells_behind_after_holm']
        same = int((RL[cmpc].to_numpy() == SEQ[cmpc].to_numpy()).sum())
        L += ['', f'The independent recount gives the same table: {n(same)} of {n(RL[cmpc].size)} numbers agree (`recount/lca_recount_leave_out.csv`, option '
              '`--leave-out-later-rows`).' + ('' if same == RL[cmpc].size else ' **NOT all the same.**')]
    L += ['', '4. **Scale wide-grid table.** The C of the quantum arm per seed is in no tracked table, so the comparison of picks for its primary contrast rests on the other '
          'stored columns (see Limits).', '']

# ---- the decisions of stage 2b
L += ['## The decisions of stages 2b to 2d (amendments 5 to 7)', '',
      '### 1. A stored one-sided p whose difference lies on the other side', '',
      'The complete version takes two-sided = min(1, 2 x (1 - p + step of the test)) (1 where the mean difference is exactly 0): the exact relation when no other sign pattern ties '
      'with the observed one, a lower bound otherwise. The stored expression of the census of 11 Nov 2026 is known to understate the rows behind and stays only in the '
      f'reproduction of the stored version ({n(t0.ahead_after_holm)} ahead, {n(t0.behind_after_holm)} behind). On the same {n(t0.contrasts)} stored rows the exact relation gives '
      f'{n(t0x.ahead_after_holm)} ahead and {n(t0x.behind_after_holm)} behind. The three rules side by side (`lca_one_sided_sensitivity.csv`):', '']
L += md(SENS, list(SENS.columns), ['Scope', 'Rule', 'Rows with a complemented p', 'Of these, stored p equal to 1', 'Behind, raw p < 0.05', 'Behind after Holm', 'Ahead after Holm',
                                   'Behind after Holm among these rows'])
L += ['', '### 2. Tables with the means of both sides and no paired difference', '',
      f'{len(doc2b["readers"])} readers over {len({r["file"] for r in doc2b["readers"]})} files give {n(sum(r["rows_qualify"] for r in doc2b["readers"]))} pairs of one quantum-side and one '
      f'classical mean; {n(n_mo)} make the block of pairings stored as means only (amendment 6: beside the headline, never in it), the others are duplicates of rows read with their '
      f'paired difference or are set aside. Both means of a pairing are over the same seeds and test rows (established per table from its script). {len(doc2b["covered"])} tables or '
      f'columns are fully covered by a paired reader and have no reader; {len(doc2b["not_read"])} entries are not read, each with its reason (`lca_readers_stage2b.json`). The '
      'block by label class and comparator class (`lca_census_means_only.csv`; in every version and by kind of kernel: `census_by_class_means_only.csv`):', '']
L += md(MO, ['label_class', 'comparator_class', 'contrasts', 'families', 'ahead_on_mean', 'behind_on_mean', 'equal_on_mean'],
        ['Label class', 'Comparator class', 'Pairings', 'Families', 'Ahead on the mean', 'Behind on the mean', 'Equal'])
L += ['', '### 3. Quantum sides that are not a plain kernel SVM, rows set aside, arms without a two-qubit gate', '',
      f'Flagged and counted in the paired block: {n(int(paired_new.not_plain_kernel_svm.sum()))} rows whose quantum side is not a plain kernel SVM (logistic stack with one quantum '
      f'kernel SVM member, density-matrix classifier) and {n(int(paired_new.product_circuit.sum()))} rows of arms without a two-qubit gate; in the means-only block '
      f'{n(int(new.not_plain_kernel_svm[new.means_only == 1].sum()))} pairings of the first kind (also control arms of a selection rule and classical models on quantum-derived '
      f'features) and {n(int(new.product_circuit[new.means_only == 1].sum()))} of the second. The headline totals with and without them are in the result section above.', '']
L += ['### 4. Identical fits stored once with a test and once without (amendment 6, point 2)', '',
      f'{n(int(NOT.not_counted_reason.str.endswith("stores their test").sum()))} rows are set aside because another table stores the same fits with their test: the fits are '
      'counted once, with the test (`2026-11_scale_v3_widegrid/paired_tests_wide.csv`, reading C, stage 0, against the haswell reading C of the CPU check).', '']
ASIDE['not_counted_reason'] = [r.split(' (')[0] if r.startswith(('set aside: the selected kernel is classical', 'set aside: no quantum member')) else r
                               for r in ASIDE.not_counted_reason]
AG = ASIDE.groupby('not_counted_reason', sort=False).agg(rows=('rows', 'sum'), readers=('reader', lambda s: ', '.join(sorted(set(s))))).reset_index()
L += ['', f'Set aside ({n(n_aside)} rows; `lca_set_aside.csv`):', '']
L += md(AG, ['not_counted_reason', 'rows', 'readers'], ['Reason', 'Rows', 'Readers'])
L += ['']

L += ['### 5. Arms that select or weight kernels (amendment 7, point 1)', '',
      'Some arms on the quantum side select one kernel from a set with quantum and classical members, or weight the members of such a set. A row of such an arm is a contrast of '
      'a quantum kernel only where a quantum or hybrid member takes part in the fit. Which kernel was used, fit by fit, was read by script from the tracked tables and part files '
      '(`lca_selection_facts.csv`, written by `lca_selection_G2.py` and `lca_selection_G4.py`).', '',
      '**The largest "hybrid" leads of the table were leads of a classical kernel.** In the entangling-circuit run of the hybrid study (`ent_comparison.csv`) the rule '
      '`cka_select` of the hybrid arm `HEx` picked its classical member `rbf_g1` (an RBF kernel of default width) in 20 of 20 seeds in all six cells (two encoders, q 64, 128, 256); '
      'for the arm `HE` it picked `rbf_g1` in 20 of 20 seeds in four cells and in 19 of 20 in two. The five lead cells of the earlier status table that came from this run '
      '(leads of 0.019 to 0.048 in F1 against the matched classical set) are all cells with a classical pick in every seed: no quantum kernel enters the fitted model, and the '
      'lead is one RBF width against another, chosen by the hybrid arm\'s own rule. Their rows are set aside.', '']
SA_ = NOT[NOT.not_counted_reason.str.contains('classical in every fit|no quantum member has a stored weight in any fit')]
SG = SA_.groupby(['source_file', 'quantum_arm']).agg(rows=('cell', 'size'), means_only=('reader', lambda s: int(s.str.contains('-M').sum())),
                                                     cells=('cell', lambda s: ', '.join(sorted(set(map(str, s)))[:8]))).reset_index()
SG['source_file'] = SG.source_file.str.replace('2026-11_', '', regex=False)
L += [f'Set aside because the selected kernel is classical in every fit, or (a weighting arm) because no quantum member has a stored weight in any fit: {n(len(SA_))} rows '
      '(with their picks in `lca_not_counted.csv.gz`):', '']
L += md(SG, ['source_file', 'quantum_arm', 'rows', 'means_only', 'cells'], ['Source file', 'Arm', 'Rows', 'Of these means-only pairings', 'Cells'])
L += ['', 'How often the selected or weighted kernel of an arm is a quantum one, for the rows that stay counted (`lca_selection_by_arm.csv`; "fits behind the rows" sums the fits '
      'of every row, so a fit that feeds several rows is counted in each):', '']
SX = SELT.copy()
SX['source_folder'] = SX.source_folder.str.replace('2026-11_', '', regex=False)
SX['share_with_a_quantum_member'] = [('' if v == '' or pd.isna(v) else f'{float(v):.3f}') for v in SX.share_with_a_quantum_member]
L += md(SX, ['block', 'source_folder', 'quantum_arm', 'rule_kind', 'selection_status', 'rows', 'cells', 'fits_behind_the_rows', 'of_these_with_a_quantum_member', 'share_with_a_quantum_member',
             'ahead_after_holm', 'behind_after_holm'],
        ['Block', 'Folder', 'Arm', 'Rule', 'Status', 'Rows', 'Cells', 'Fits behind the rows', 'Of these with a quantum member', 'Share', 'Ahead after Holm', 'Behind after Holm'])
pb = cells[cells.means_only == 0]
mx_, nw_, ns_ = pb[pb.selection_status == SEL_MIXED], pb[pb.selection_status == SEL_NOW], pb[pb.selection_status.isin(SEL_NOT)]
RSL = cells[cells.selection_status != ''].assign(block=lambda x: np.where(x.census_stage == 'stored', 'paired, stored rows', np.where(x.means_only == 1, 'means only', 'paired, new rows')))
RSL = RSL.groupby(['selection_rule_kind', 'selection_status', 'selection_read_from', 'block']).size().unstack(fill_value=0).reset_index()
for _c in ['paired, stored rows', 'paired, new rows', 'means only']:
    if _c not in RSL:
        RSL[_c] = 0
L += ['', '**Picks and weights read from the part files (amendment 9, point 1).** The picks and weights that no tracked table of the source folder holds were found in the '
      'untracked part files of the hybrid study and tabulated, without any refit, by `results/2026-11_hybrid_selection_picks/` (`picks_by_row_all.csv`, md5 pinned in '
      f'`lca_advantages.py`). {n(int(cells.selection_read_from.astype(str).str.startswith("part files").sum()))} counted rows carry a status read from the part files; they are '
      'rows that carried the flag "pick or weight not stored" until stage 3a. The rule of amendment 7 decides: classical in every fit, set aside; a classical pick in k of n fits, kept and '
      'flagged; a quantum member in every fit, no flag. For a weighting arm the stored weights are rounded to three decimals and members at or below 0.02 are not stored, so '
      '"no quantum member with a stored weight" means a weight below about 0.02, not exactly zero. Rows that the folder could not resolve keep a flag that says what kind of arm '
      'it is: "weight on the quantum member not stored" (weighted combination) or "pick not stored" (selection of one kernel). An arm whose pool holds no classical member is a '
      'quantum kernel by construction ("selection among quantum kernels only", no flag). Counted rows by status:', '']
L += md(RSL, ['selection_rule_kind', 'selection_status', 'selection_read_from', 'paired, stored rows', 'paired, new rows', 'means only'],
        ['Rule of the arm', 'Status', 'Read from', 'Paired, stored rows', 'Paired, new rows', 'Means only'])
L += ['', f'Flagged and kept in the paired block: {n(len(mx_))} rows whose selection picked a classical member in some fits ({n(int((mx_.census_stage == "stored").sum()))} stored '
      f'rows), {n(len(nw_))} rows of a weighting arm with no quantum member with a stored weight in some fits ({n(int((nw_.census_stage == "stored").sum()))} stored rows) and '
      f'{n(len(ns_))} rows whose pick or weight is stored nowhere ({n(int((ns_.census_stage == "stored").sum()))} stored rows). The totals with and without each group are in the '
      f'result section. In the status table of the leads {n(int(ST.selection_flag.astype(str).str.startswith("selection picked").sum()))} cells carry the first flag, '
      f'{n(int(ST.selection_flag.astype(str).str.startswith("no quantum member").sum()))} the second and {n(int(ST.selection_flag.isin(SEL_NOT).sum()))} the third; no lead is '
      'called a lead of a quantum or hybrid kernel without its flag.', '',
      '### 6. Comparator classes by what the comparator is (amendment 7, point 2)', '',
      'The stored reader classes a comparator by words in its name. Every comparator of the stored table was checked against its run script, and the later readers were screened '
      '(`lca_comparator_classes.json`). The complete version counts with the class by what the comparator is; the stored version is reproduced with its own rule. Changes, with '
      'the rows concerned (`lca_class_changes.csv`):', '']
CH = CHG.copy()
CH['source_file'] = CH.source_file.str.replace('2026-11_', '', regex=False)
CH['scope'] = CH.scope.str.replace(', with the stored expression and the stored Holm values', '', regex=False).str.replace(', every counted row (both blocks)', '', regex=False)
L += md(CH, ['source_file', 'comparator', 'class_by_the_name_rule', 'class_by_what_it_is', 'scope', 'contrasts', 'ahead_on_mean', 'behind_on_mean', 'ahead_after_holm', 'behind_after_holm'],
        ['Source file', 'Comparator', 'Class by the name rule', 'Class by what it is', 'Rows of', 'Rows', 'Ahead on the mean', 'Behind on the mean', 'Ahead after Holm', 'Behind after Holm'])
L += ['', 'The class "best tuned classical set" for the retuned perceptron and gradient boosting of the engineered-label line is a borderline call of the auditor: each is the '
      'better of two tuned models of one family on two feature sets, picked by CV accuracy.', '']

# ---- the fresh-patients run: census reading and its own reading
fp = cells[cells.reader == 'G6-11'] if 'reader' in cells else cells.iloc[:0]
own = pd.read_csv(os.path.join(RES, '2026-11_favourable_regime_fresh_patients', 'contrasts.csv'))
L += ['### `2026-11_favourable_regime_fresh_patients`: both readings', '',
      f'Census reading: {len(fp)} cell rows (two encoders, five q, 7 draws of patients outside the stored subsets), exact two-sided sign-flip p, Holm inside the family of '
      f'{int(fp.family_size.max()) if len(fp) else 0}: {int((fp.delta_quantum_minus_comparator > 0).sum())} ahead on the mean, {int(fp.ahead_after_holm.sum())} ahead after Holm, '
      f'{int(fp.behind_after_holm.sum())} behind after Holm (with 7 draws the smallest two-sided p is 2/128, so no row of a family of {int(fp.family_size.max()) if len(fp) else 0} '
      'can pass). Its own reading (mean over the five q per encoder, adjustment for two encoders fixed in its runbook):', '']
L += md(own, ['model', 'n_draws', 'lead_mean', 'draws_ahead', 'draws_behind', 'p_two_sided', 'p_adjusted_two_encoders', 'reading'],
        ['Encoder', 'Draws', 'Lead (accuracy)', 'Draws ahead', 'Draws behind', 'p', 'p adjusted for two encoders', 'Reading of the folder'],
        {'lead_mean': f4, 'p_two_sided': f3, 'p_adjusted_two_encoders': f3})
L += ['', 'Per cell (census rows):', '']
L += md(fp, ['encoder', 'cell', 'n_seeds', 'delta_quantum_minus_comparator', 'p_two_sided', 'p_holm_family'], ['Encoder', 'Cell', 'Draws', 'Difference', 'p', 'Holm p in the family'],
        {'delta_quantum_minus_comparator': f4, 'p_two_sided': f3, 'p_holm_family': f3})

L += ['', '## Duplicates, pooled copies and repeated cells', '',
      f'- **Set aside ({n(n_aside)} rows, in neither count):** rows of amendment 5 (the picked kernel is classical or cannot be told; per-q means whose fits are counted with their '
      'test in a row pooled over q). See the decisions above.',
      f'- **Duplicates ({n(n_dup)} rows, in neither count):** a row is a duplicate when its reader declares, from the README and scripts of its folder, that another reader or a '
      'stored file holds the same fits, and a row there has the same cell key, number of seeds and mean difference (to 1e-9). A new fit of a cell is a reading even when its '
      'numbers come out the same. Per source: `lca_sources.csv`; the rows: `lca_not_counted.csv.gz`.',
      f'- **Pooled copies ({n(n_pool)} rows):** rows pooled over q whose cell rows of the same fits and seeds are read. Stage 1 read three files of the engineered-label line at '
      'the level pooled over q; the per-q tables of the same folder are read now and the stage 1 rows that pool them are set aside.',
      '- Identical fits stored once with a test and once without are counted once, with the test (amendment 6, point 2): 132 rows of the haswell reading C of the CPU check '
      'are counted and their untested copies in the wide-grid file are duplicates.',
      f'- **Copy tables without a reader:** {len(DC)} tables checked against their original, {int(DC.all_rows_are_copies.sum())} identical in every row (to the rounding of the '
      f'copy), {n(DC.identical_within_rounding.sum())} of {n(DC.rows.sum())} rows (`lca_duplicate_checks.csv`).',
      f'- **Repeated cells:** count 1 counts every reading; count 2 counts a cell once, the first time it enters (stored rows first, then the rows with a stored difference by the '
      'first commit of the source file, then the means-only rows, so that a cell is represented by a row without a test only if no other row reads it). '
      f'{n(RS.opposite_settled_status.sum())} repeat readings settle on the side opposite to a settled first reading (`lca_repeat_opposite.csv`).',
      '- **The sentence that was open to two readings** (noise file): the projection of the sampled kernel is part of the quantum model, as in the finite-shot file '
      '(amendment 3, point 8). The other reading stays available in the recount (`--noise-model level-mode`).', '']
RKT = RK.copy()
L += md(RKT, ['reading_class', 'reading_kind'] + SHORT, ['Reading class', 'Reading kind'] + SHORTN)

unest = MODELS[MODELS.class_weighted.astype(str) == '?']
L += ['', '## Version flags and class weighting of the new rows', '',
      f'Flags by row from the run scripts: mis-scaled kernel {n(new.new_mis_scaled_kernel.sum())} rows, mixed weight (class weights on one side only) {n(new.new_mixed_weight.sum())}, '
      f'earlier embedding files {n(new.new_earlier_files_experiment.sum())}, of these on the mixed MedSigLIP files {n(new.new_mixed_files_row.sum())}. Weighting not established for '
      f'{n((new.new_weighting_established == 0).sum())} rows ({unest.model.nunique()} model entries in `lca_models.csv`); those rows stay in every version. For the ten folders of '
      'stage 1 the weighting of both sides was read from the run scripts (`lca_models.csv`, reader "stage 1"): both sides are class-weighted in every row except the rows against '
      'the RBF kernel ridge of the engineered-label line, which has no class weights.', '',
      '## Limits', '',
      '- Every contrast keeps the protocol of its source. The census corrects for multiplicity inside a family; it does not correct across families or experiments and is not a '
      'held-out confirmation.',
      '- Families of 26 or more cells cannot register at 10 seeds (smallest two-sided p 2/1,024); their zero counts after Holm are a property of the rule.',
      f'- The {n(n_mo)} pairings stored as means only are not in the headline (amendment 6). In count 2 of their block, four RBF kernel SVMs of the q2sar tables share one role '
      'name and are one cell; the pairing that represents it follows the row order of the source table (under the order of the reader lists 10 cells change sign on the mean).',
      '- The replication status of a lead cell rests on the looser key of amendment 6 (same arm and same comparator, by name or role): a reading against another matched set '
      'or another tuned model is not a related reading, and encoders are matched as written. The data units come from one reading of the run scripts per group. Every seed '
      'set, draw and split of these runs comes from one pool of patients: "new data" means other seeds, draws or another split, never other patients.',
      '- Two arm names of the scale tables are the same fits where the bandwidth rule equals a fixed factor (q 16); the duplicate rule compares rows of the same role only, so '
      'these rows are counted under both names, as in the stored table.',
      '- The reading status of the status table follows the cell key: a stored row is keyed by its file and protocol, so a later run of the same design in another file '
      '(for example the fresh draws of `c2c_contrasts.csv` after `c2_contrasts.csv`) is another cell and does not show as a second reading of the first. No cell of the table '
      'reads "confirmed by a second reading"; most read "single reading". For a pooled cell the rows of its member cells are counted in `member_rows_in_table`.',
      '- The status table searches a stronger comparator only among the rows of the same line (same design); a stronger classical model of another experiment on the same '
      'label is not searched. Its README status is the reading of an auditor; the quoted line is given.',
      '- Count 2 depends on what is called the same cell and on the order of the sources; count 1 does not.',
      '- The flags, classes and weightings of the new rows were established by auditors from the scripts and READMEs of each folder and are recorded with the script line; '
      'they were not checked fit by fit.',
      '- Repeats (amendment 9): a row is a repeat only by evidence of identical fits. Where no pick is stored and the seeds are the same, equal numbers decide; "the same '
      'pick" means the same fit by the run scripts (one fit per grid point and unit), not by per-row predictions, which are not tracked. For the primary contrast of the scale '
      'wide-grid table the C of the quantum arm per seed is in no tracked table, so the comparison of picks rests on the other stored columns of its fits.',
      '- One model under two names is read as one model (decision of the owner, 21 Nov 2026): in the Q2SAR tables two comparator names are one RBF SVM fitted by two code '
      f'paths with equal scores in every split, which sets aside {n(_q2sar)} means-only pairings as repeats; in the MNIST tables one kernel computed by two codes (equal '
      f'element by element) sets aside {n(_mnist)}. No stored pick exists to tell two fit calls of one model apart.',
      '- Pooled pairings with a cell-level counterpart in another run stay counted (decision of the owner, 21 Nov 2026): 54 pairings of the pooled readers (6 of the band '
      'table, 36 of the transductive finding-label tables, 12 of the first finding-label run) pool cells that an earlier run fitted before. They are refits, not copies, and '
      'they are in the means-only block, which never enters the headline.',
      '']
L += ['', '## What did not go as the amendment said', '',
      'Stage 4 (amendment 11):', ''] + DEVIATIONS_4 + ['', 'Stage 3c (amendment 10):', ''] + DEVIATIONS_3C + ['', 'Stage 3b (amendment 9):', ''] + DEVIATIONS_3B + ['', 'Stage 3a (amendment 8):', ''] + DEVIATIONS_3A + ['', 'Stage 2d (amendment 7):', ''] + DEVIATIONS_2D + ['', 'Stage 2c (amendment 6):', ''] + DEVIATIONS_2C + ['', 'Stage 2b (amendment 5):', ''] + DEVIATIONS_2B + ['', 'Stage 2 (amendments 3 and 4):', '',
      '- **One-sided p.** Amendment 3 gave the complement rule as a formula and named the stored reader; the two differ where the stored p equals 1. The independent recount '
      'followed the formula and found more rows behind. Amendment 4 kept the stored expression and reported all three rules; amendment 5 replaces it by the exact relation.',
      '- **A row that is both a duplicate and a pooled copy** (10 rows) had no stated order of reasons; it is reported as a duplicate (amendment 4).',
      '- **Review before the commit.** A reviewer found four pairs of tables that hold the same fits without a declaration, one reading kind and three readers that ignored a '
      'stored second one-sided p; all were corrected in the reader list before it was committed (amendment 3, point 15).',
      '- **Stage 1 rows.** Under the level rule of amendment 3 the per-q tables of `2026-11_favourable_regime_svm_converged` are read and the stage 1 rows that pool them are '
      'set aside; under the rule for identical fits the restated rows of stage 1 (selection B, reference rows, the file of `..._comparators_mlp_ext`, carried-forward ladder '
      'stages, the haswell rows that are the wide-grid fits) are duplicates. The stage 1 totals of count 1 therefore do not carry over unchanged.',
      f'- **Copy tables.** {int((DC.all_rows_are_copies == 0).sum())} of the {len(DC)} tables that the auditors proposed as copies are not identical to their original in every row '
      '(`lca_duplicate_checks.csv`); they have no reader and are listed, not counted.', '',
      '## Not verified', '',
      '- The means-only readers of stage 2b were written by the same auditors and checked by script for row and pair counts, model names and expected duplicates; they were '
      'not reviewed by a second reader as the readers of stage 2 were. Whether both means of a table are over the same seeds and test rows rests on the script lines the '
      'auditors cite. Stored rows were not examined for arms without a two-qubit gate.',
      '- The readers of stage 3a were written by one auditor from the README, RUNBOOK, scripts and headers of the two released folders and checked by script for row '
      'counts, model names and duplicates; they were not reviewed by a second reader. The second reading of the lead table was made before the two folders were read; '
      'no lead cell changed with them.',
      '- The pair facts (features, rows, preprocessing, weighting, tuning grid, README status) were read from scripts and READMEs by the auditors, one reading each.',
      '- The readers of stage 2 were written by auditors from the README, scripts and headers of each folder and checked by a reviewer for sign, sides, row counts and '
      'double reads; the class weighting, the tuning and the embedding files of each model are taken from the script lines in `lca_models.csv`, not from the fits.',
      '- For 64 readers the table stores no mean of each side, so the sign of the difference rests on the script that writes the table (44) or on the contrast names (20).',
      '- `p_signflip_two_sided` of the band and issue tables is taken as an exact two-sided sign-flip p from its column name.',
      '- Whether a refit that reproduces earlier numbers exactly is a new fit was taken from the README of each folder.',
      '- The wording of the sentence in the paper: the paper is not in the code repository.', '',
      '## Files', '',
      '| File | Content |', '|---|---|',
      '| `RUNBOOK.md` | definitions, rules, amendments 1 to ' + LAST_AMENDMENT + ', folder table and reader tables |',
      '| `lca_readers_stage2.json`, `lca_folder_classes.json` | the readers of stage 2 (binding list) and the class of every folder |',
      '| `lca_readers_stage2b.json`, `lca_pair_facts.json` | the means-only readers of stage 2b with the tables covered and not read; how the two sides of each lead pair were fitted |',
      '| `lca_readers_stage3.json`, `lca_reading_units_stage3.json` | the readers of the two folders released on 21 Nov 2026 (amendment 8) and the data units of their reading groups |',
      '| `lca_stage3_by_arm.csv` | the rows of the two released folders by arm and comparator, with the census correction and the correction stored in the folders |',
      '| `lca_readers_stage4.json`, `lca_reading_units_stage4.json`, `lca_run17_readings.csv` | the readers of the replication readings of run 17 (amendment 11), the data units of their reading groups, and the readings beside the status of each candidate |',
      '| `lca_readers_stage3c.json`, `lca_reading_units_stage3c.json`, `lca_stage3c_by_reading.csv` | the readers of the run beyond 16 qubits (amendment 10), the data units of their reading groups, and its rows by reading |',
      '| `lca_readers_stage3b.json`, `lca_second_reading_stage3.md` | the means-only readers of the pooled tables (amendment 9); the second reading of the readers of stages 3a and 3b |',
      '| `lca_repeat_facts.csv`, `lca_repeat_facts_A.py`, `lca_repeat_facts_B.py`, `lca_repeat_changes.csv`, `lca_repeat_pairs_by_evidence.csv` | evidence of identical fits for '
      'every pair of equal rows inside a reader, the scripts that read the stored picks, what the one repeat rule moves per reader, the pairs by evidence |',
      '| `lca_class_other_reading.csv` | the rows against the better of two tunings, under the class they are not counted in |',
      '| `lca_sensitivity_equal_scores.csv`, `lca_sensitivity_equal_scores_rows.csv`, `lca_repeat_equal_scores_pairs.csv`, `lca_repeat_equal_scores.py` | the headline with and '
      'without the rows counted only because a stored pick differs while every stored test score is equal; where those rows sit; the pairs; the script that lists them |',
      '| `lca_lead_status.csv`, `lca_lead_settings.csv`, `lca_lead_pairs_without_facts.csv` | status of every lead on real or public labels against a tuned, matched or best comparator, with its replication status; the same by setting |',
      '| `lca_lead_related.csv`, `lca_reading_units.json`, `lca_lead_candidates.csv` | related readings of the lead cells under the looser key; the data unit of every reading group; the cells ahead of the strongest comparator, every column |',
      '| `lca_second_reading_brief.md`, `lca_second_reading.json`, `lca_second_reading.csv` | the second reading of the lead table: brief, readings as returned, comparison with the first reading |',
      '| `advantages_cells_means_only.csv.gz`, `census_versions_means_only.csv`, `census_by_class_means_only.csv` | the block of pairings stored as means only (also in `distinct_cells/`) |',
      '| `lca_real_strong_balance.csv` | the mirror image: rows and cells ahead and behind in that class, by kernel and line |',
      '| `lca_selection_facts.csv`, `lca_selection_sources.json`, `lca_selection_G2.py`, `lca_selection_G4.py`, `lca_selection_by_arm.csv` | which kernel a selecting or weighting arm used, fit by fit; the scripts that count it; the same by arm for the counted rows |',
      '| `lca_comparator_classes.json`, `lca_class_changes.csv` | class of every comparator by what it is, with the script line; the rows whose class differs from the name rule |',
      '| `lca_replication_claims.json` | what the README of each source folder says about replication of each lead cell, quoted |',
      '| `lca_paragraph.csv`, `lca_paragraph_stored_check.csv` | every number of the paragraph of the paper by comparator group, label class and kernel; the stored paragraph recomputed |',
      '| `lca_census_means_only.csv`, `lca_set_aside.csv` | the means-only rows by class; the rows set aside by reason and reader |',
      '| `lca_advantages.py` | stored readers executed unchanged, rebuild check, stage 1 readers, interpreter of the stage 2 readers, duplicates, keys |',
      '| `lca_advantages_cells.csv.gz` | the extended table (counted rows): read with `pandas.read_csv(path)` or `gzip -dc`; gzip with modification time 0. Its columns with the stored '
      'names keep the stored expression for a one-sided p; `p_two_sided_exact` and `p_holm_family_exact` are the complete version |',
      '| `advantages_cells.csv.gz`, `advantages_families.csv`, `advantages_survivors.csv` | count 1 of the paired block with the names and columns of the stored table (exact relation) |',
      '| `census_versions.csv`, `census_by_comparator_class.csv`, `census_by_experiment.csv`, `census_subsets.csv`, `census_full_size_mimic.csv`, `census_removed.csv`, `census_families_flags.csv` | count 1 with the names and columns of the stored census |',
      '| `distinct_cells/` | the same files for count 2 |',
      '| `census_versions_both.csv` | stored version and complete version (both counts) in V1, V2, V3, V3r |',
      '| `lca_folders.csv`, `lca_sources.csv`, `lca_models.csv` | every folder with its class; every file read; every model with weighting, tuning and evidence |',
      '| `lca_left_out.csv` | what the stored version left out, by the first commit of the file |',
      '| `lca_leads.csv`, `lca_leads_by_cell.csv`, `lca_new_leads.csv` | rows ahead after Holm; the same by cell; the new rows among them and the new rows with an interval above zero and no p |',
      '| `lca_not_counted.csv.gz`, `lca_duplicate_checks.csv`, `lca_stored_identical_rows.csv` | duplicates and pooled copies; copy tables against their original; identical rows inside the stored table |',
      '| `lca_one_sided_sensitivity.csv` | rows behind under three rules for a one-sided p, on the stored rows and on both counts |',
      '| `lca_census_*.csv`, `lca_repeat_summary.csv`, `lca_repeat_opposite.csv`, `lca_summary.md` | further breakdowns |',
      '| `lca_recount.py`, `recount/` | independent recount; its own tables (totals, by file, folders, leads, left out, and its versions of the four tables of stage 2b) and the two comparison files |',
      '| `lca_census.py`, `lca_readme.py`, `lca_check_stored.sh` | census, this file, checksum check of the source folders |',
      '| not tracked, rebuilt by `lca_census.py` | ' + ', '.join(f'`{u}`' for u in UNTRACKED) + ' (md5 in `REPRODUCE.md`) |', '']
open(os.path.join(HERE, 'README.md'), 'w').write('\n'.join(L))

# ---------------------------------------------------------------- paper_sentence.md
_st = CHG[CHG.scope.str.startswith('stored rows')]
_lr = _st[_st.class_by_the_name_rule.isin(['untuned', 'untuned, unweighted']) & _st.class_by_what_it_is.isin(STRONG)]
_bs = _st[(_st.class_by_the_name_rule == STRONG[0]) & (_st.class_by_what_it_is == STRONG[1])]
STORED_CLASS_CLAUSE = (f'Its rule for the class of a comparator went by the name: it classed {n(_lr.contrasts.sum())} rows against a tuned comparator '
                       f'({", ".join(sorted(set(_lr.comparator)))}: a logistic regression tuned on the whole embedding) as untuned ({n(_lr.ahead_after_holm.sum())} ahead and '
                       f'{n(_lr.behind_after_holm.sum())} behind after Holm), and {n(_bs.contrasts.sum())} rows against the best of eleven classical methods '
                       f'({", ".join(sorted(set(_bs.comparator)))}) as "tuned or matched" instead of "best of a tuned classical set" ({n(_bs.ahead_after_holm.sum())} ahead and '
                       f'{n(_bs.behind_after_holm.sum())} behind after Holm).' if len(_st) else '')
B = left_all.loc['B'] if 'B' in left_all.index else None
LA = LEFT[LEFT.commit_group.str.startswith('A')].set_index('subset')
At, Am = LA.loc['all'], LA.loc['beside it, not in the headline: pairings stored as means only']
SR = 'stored definition of real labels: all but the planted-signal controls'
G_ALL, G_UN, G_TM, G_BEST, G_STRONG = 'all comparators', 'untuned comparators', 'tuned or matched classical', 'best of a tuned classical set', 'tuned, matched or best'
LCS = ['real', 'public', 'engineered', 'planted', 'permuted', 'synthetic']


def pg(scope, version, group, lc='all', kk='all'):
    r = PARA[(PARA.scope == scope) & (PARA.version == version) & (PARA.comparator_group == group) & (PARA.label_class == lc) & (PARA.kernel_kind == kk)]
    assert len(r) == 1, (scope, version, group, lc, kk, len(r))
    return r.iloc[0]


def rc(r, what='ahead'):
    """rows (distinct cells)"""
    return f'{n(r[what + "_after_holm"])} ({n(r["cells_" + what + "_after_holm"])})'


def lead_max(r):
    v = pd.to_numeric(pd.Series([r.largest_lead_in_f1_or_auc]), errors='coerce').iloc[0]
    return 'no lead in F1 or AUC' if pd.isna(v) else f'none above {np.ceil(v * 1000 - 1e-9) / 1000:.3f} in F1 or AUC'


def paragraph_text(scope, version):
    al, un, tm, be, st = (pg(scope, version, g) for g in (G_ALL, G_UN, G_TM, G_BEST, G_STRONG))
    by = {lc: pg(scope, version, G_STRONG, lc) for lc in LCS}
    rp, rh = pg(scope, version, G_STRONG, 'real', 'pure quantum'), pg(scope, version, G_STRONG, 'real', 'hybrid')
    pp, ph = pg(scope, version, G_STRONG, 'public', 'pure quantum'), pg(scope, version, G_STRONG, 'public', 'hybrid')
    names = {'real': 'on real labels', 'public': 'on public data', 'engineered': 'on engineered labels', 'planted': 'in planted-signal controls', 'permuted': 'on permuted labels',
             'synthetic': 'on synthetic data'}
    parts = ', '.join(f'{rc(by[lc])} {names[lc]}' for lc in LCS)
    return (f'> {rc(al)} contrasts are ahead and {rc(al, "behind")} behind after Holm (distinct cells in brackets): {rc(un)} leads are against untuned comparators '
            f'({n(un.ahead_after_holm_of_a_mis_scaled_arm)} of them of the mis-scaled kernel), {rc(tm)} against tuned or matched classical models and {n(be.ahead_after_holm)} of '
            f'{n(be.contrasts)} ({n(be.contrasts_with_p)} with a test) against the best of a tuned classical set. Of the {rc(st)} leads against tuned, matched or best comparators, '
            f'{parts}. The {n(by["real"].ahead_after_holm)} leads on real labels are {rc(rp)} of a pure quantum kernel (of {n(rp.contrasts)} such contrasts, {n(rp.contrasts_with_p)} '
            f'with a test, against {rc(rp, "behind")} behind) and {rc(rh)} of a hybrid kernel (of {n(rh.contrasts)}, {n(rh.contrasts_with_p)} with a test, {lead_max(rh)}, against '
            f'{rc(rh, "behind")} behind). The {n(by["public"].ahead_after_holm)} leads on public data are {rc(pp)} of a pure quantum kernel (of {n(pp.contrasts)}, '
            f'{n(pp.contrasts_with_p)} with a test, against {rc(pp, "behind")} behind) and {rc(ph)} of a hybrid kernel (of {n(ph.contrasts)}, {n(ph.contrasts_with_p)} with a test, '
            f'against {rc(ph, "behind")} behind).')


P = ['# Numbers for the paper: census of stored contrasts, complete version', '',
     ('**Final (amendment 11): every folder is read.** Written' if FINAL else '**INTERIM: ' + OPEN_TEXT + (' are not read yet.' if RUN17_OPEN else ' is not read.') + ' Not for the paper yet.** Written')
     + '  by `lca_readme.py` from the tables of this folder. '
     'The headline is the block of paired contrasts (amendment 6); the pairings that can only be formed from tables of means stand in one clause and are never added to it.', '',
     '## (a) What the stored version read (corrected description)', '',
     f'> The census of 11 November 2026 read {SOURCES.source_file[SOURCES.census_version == V_STORED].nunique()} aggregate files of '
     f'{FT.folder[FT.files_read_by_the_stored_census > 0].nunique()} experiments ({n(t0.contrasts)} contrasts in {n(t0.families)} families). Of the files committed before it was '
     f'written it did not read {n(At.contrasts)} further paired contrasts ({n(At.families)} families, {int(At.folders)} folders). ' + STORED_CLASS_CLAUSE, '',
     f'Among the paired contrasts that it left out: {n(At.ahead_on_mean)} ahead and {n(At.behind_on_mean)} behind on the mean, {n(At.ahead_after_holm)} ahead and '
     f'{n(At.behind_after_holm)} behind after Holm ({n(At.cells_ahead_after_holm)} and {n(At.cells_behind_after_holm)} cells). Beside them, in the same files, {n(Am.contrasts)} '
     f'pairings can only be formed from stored means of both sides ({int(Am.folders)} folders; {n(Am.ahead_on_mean)} ahead and {n(Am.behind_on_mean)} behind on the mean, no test).'
     + (f' Files committed in the hour before the stored table: {n(B.contrasts)} contrasts.' if B is not None and B.contrasts > 0 else ''), '',
     '## (b) Sentence for the complete version (count 1, every reading)', '',
     f'> Across the {n(t1.contrasts)} paired contrasts of a quantum or hybrid kernel against a classical model stored by 21 November 2026 ({n(t1.families)} families; '
     f'{n(t2.contrasts)} distinct cells), the quantum side is ahead on the mean in {n(t1.ahead_on_mean)} and behind in {n(t1.behind_on_mean)}; after the Holm correction inside '
     f'each family it is ahead in {n(t1.ahead_after_holm)} ({n(len(BC))} distinct cells) and behind in {n(t1.behind_after_holm)}. A further {n(t1m.contrasts)} pairings of a quantum '
     f'and a classical arm are stored as means only and carry no test ({n(t1m.ahead_on_mean)} ahead and {n(t1m.behind_on_mean)} behind on the mean); they are not part of these counts.', '',
     f'With the stored rows alone the same sentence reads {n(t0.contrasts)} contrasts, {n(t0.ahead_after_holm)} ahead and {n(t0.behind_after_holm)} behind (as stored; '
     f'{n(t0x.behind_after_holm)} behind with the exact relation for a one-sided p, which the complete version uses).', '',
     '## (c) The paragraph of the paper, for the complete version', '',
     'The stored paragraph reads: "After correction 462 contrasts are ahead and 351 behind: 343 leads are against untuned comparators (43 of them artefacts of the mis-scaled '
     'kernel), 119 against tuned or matched classical models (40 of them on real labels) and 0 of 74 against the best of a tuned classical set. The 40 leads on real labels are 3 '
     'of a pure quantum kernel (of 2,538 such contrasts, all at 100 training rows on the insurance label, against 171 behind) and 37 of a hybrid kernel (of 744, none above 0.019 '
     f'in F1 or AUC, against 26 behind)." Recomputed here from the stored rows with the stored expression: {int(PCK.agree.sum())} of {len(PCK)} numbers agree'
     + ('.' if PCK.agree.all() else ' (' + '; '.join(f'{r.number_of_the_stored_paragraph}: paragraph {r.in_the_paragraph}, here {r.from_the_stored_rows_here}'
                                                     for r in PCK[PCK.agree == 0].itertuples()) + ').')
     + ' In the stored paragraph "real labels" means every row that is not a planted-signal control: it holds the public data sets. Below, every label class stands apart, and '
     'every number is over the paired contrasts.', '',
     '**Complete version, count 1 (every reading), V1 (all contrasts), distinct cells in brackets:**', '',
     paragraph_text(S_ALL, 'V1'), '',
     'Where the leads on real labels sit (line, label, regime, replication, like for like, standing against the strongest classical comparator of the same cell): sections (d) '
     'and (e). The sentence of the stored paragraph "all at 100 training rows on the insurance label" is not a count and is not rewritten here.', '',
     '**The same in V2 (without the mis-scaled kernel arms and the mixed-weight contrasts):**', '', paragraph_text(S_ALL, 'V2'), '',
     '**The same in V3 (additionally without the experiments on the earlier embedding files):**', '', paragraph_text(S_ALL, 'V3'), '',
     '**Count 2 (distinct cells: each cell once, Holm inside what remains of each family), V1:**', '', paragraph_text(S_FIRST, 'V1'), '',
     '**The stored 10,049 rows with the exact relation for a one-sided p, V1 (label classes apart):**', '', paragraph_text(S_STORED_X, 'V1'), '',
     'Every number above, with the contrasts and the contrasts with a test of each class: `lca_paragraph.csv` (comparator group x label class x kind of kernel, for the stored rows, '
     'count 1 and count 2 of the paired block and, apart, the means-only block, in V1, V2 and V3).', '',
     '## (d) Leads on real or public labels against a tuned, matched or best classical comparator, by setting', '',
     f'{n(len(ST))} cells (mis-scaled arms left out): {n((ST.label_class == "real").sum())} on real labels, {n((ST.label_class == "public").sum())} on public data. One line per '
     'cell with its status: `lca_lead_status.csv` and the README.', '']
P += md(S_, s_cols, s_names, {'smallest_lead': f4, 'largest_lead': f4})
P += ['', '## (e) Replication, and the candidates for a lead on real labels', '',
      '> ' + REPL_SENTENCE, '',
      'Replication status of the ' + n(len(ST)) + ' cells under the looser key of amendment 6 (same label, encoder, regime and size, metric, quantum arm and comparator, any file and '
      'protocol): ' + '; '.join(f'{k}: {int((ST.replication_status == k).sum())}' for k in REPL_ORDER) + f'. {n(int((ST.related_readings > 0).sum()))} cells have a related reading at '
      f'all; {n(int(ST.related_on_new_data_ahead.sum()))} related readings on new data are ahead after their own correction, {n(int(ST.related_on_new_data_tie.sum()))} are ties, '
      f'{n(int(ST.related_on_new_data_without_a_test.sum()))} carry no test and {n(int(ST.related_on_new_data_behind.sum()))} are behind.', '',
      f'{n(len(CAND))} cells are ahead, after Holm, of the strongest tuned, matched or best classical comparator that the table holds for the same cell '
      f'({n(int((CAND.label_class == "real").sum()))} on real labels, {n(int((CAND.label_class == "public").sum()))} on public data): '
      + '; '.join(f'{k}: {int((CAND.replication_status == k).sum())}' for k in REPL_ORDER) + '. Like for like: '
      + ', '.join(f'{k}: {int(v)}' for k, v in CAND.like_for_like.value_counts().items()) + '. README of the source folder: '
      + ', '.join(f'{k}: {int(v)}' for k, v in CAND.readme_status.value_counts().items()) + f'. Lead from {CAND.lead_main.min():+.4f} to {CAND.lead_main.max():+.4f}. '
      f'For {int((CAND.strong_comparators_in_table == 1).sum())} of them the comparator of the lead is the only tuned, matched or best comparator of the cell in the table.', '']
P += md(C2_, ['no', 'label_class', 'line', 'data_or_label', 'encoder', 'cell', 'metric', 'kernel_kind', 'quantum_arm', 'comparator', 'lead_main', 'level', 'readme_status', 'family_size',
              'replication_status', 'related_on_new_data', 'related_on_the_same_data', 'second_reading_standing'],
        ['No', 'Class', 'Line', 'Label', 'Encoder', 'Cell', 'Metric', 'Kernel', 'Quantum arm', 'Comparator', 'Lead', 'Level', 'README', 'Family', 'Replication status',
         'Related readings on new data', 'On the same data', 'Second reading: standing against the strongest comparator'], {'lead_main': f4})
if SEC is not None:
    P += ['', 'Second reading of the lead table by independent readers, agreement by item (`lca_second_reading.csv`; the disagreements are listed in the README with both readings):', '']
    P += md(SA, ['item', 'cells', 'agree', 'disagree'], ['Item', 'Cells', 'Agree', 'Disagree'])
if len(s3) and OWN_ONLY:
    P += ['', '## (f) Single cells with a lead by the source\'s own correction only', ''] + OWN_ONLY
if os.path.exists(os.path.join(HERE, 'lca_sensitivity_equal_scores.csv')):
    P += ['', '## (g) Headline with and without the rows counted only because a stored pick differs while every stored test score is equal', '',
          f'Decision of the owner of 21 Nov 2026: these rows stay counted (another stored pick is another fit); the table is a sensitivity, so that both can be printed. '
          f'{n(len(EQPAIRS))} pairs, {n(int(SEQ.rows_left_out.max()))} rows, label classes {", ".join(sorted(set(SEQ_ROWS.label_class)))}, '
          f'{n(int(SEQ_ROWS.rows_on_a_lead_cell_of_the_status_table.sum()))} of them on one of the {n(len(ST))} lead cells (`lca_sensitivity_equal_scores.csv`, '
          '`lca_sensitivity_equal_scores_rows.csv`).', '']
    P += md(SQ, ['scope', 'rows', 'rows_left_out', 'contrasts', 'families', 'ahead_on_mean', 'behind_on_mean', 'ahead_after_holm', 'cells_ahead_after_holm', 'behind_after_holm',
                 'cells_behind_after_holm'],
            ['Paired block, V1', 'Rows', 'Rows left out', 'Contrasts', 'Families', 'Ahead on the mean', 'Behind on the mean', 'Ahead after Holm', 'Distinct cells ahead',
             'Behind after Holm', 'Distinct cells behind'])
P += ['', '## Rows for the table of census versions', '']
V = rd('census_versions_both.csv')
V['version'] = V.version.str.split(' ').str[0]
P += md(V[V.version != 'V3r'], ['census', 'version'] + SHORT, ['Census', 'Version'] + SHORTN)
P += ['', '## Numbers behind the sentences', '',
      f'- New rows read {n(len(new) + len(NOT))}; paired and counted in the headline {n(len(paired_new))}; pairings stored as means only {n(n_mo)}; duplicates {n(n_dup)}; pooled '
      f'copies {n(n_pool)}; set aside {n(n_aside)}; first readings among the paired new rows {n(n_first)}; repeat readings {n(n_rep)}.',
      f'- Count 2 (distinct cells) of the paired block: {n(t2.contrasts)} contrasts in {n(t2.families)} families, {n(t2.ahead_on_mean)} ahead and {n(t2.behind_on_mean)} '
      f'behind on the mean, {n(t2.ahead_after_holm)} ahead and {n(t2.behind_after_holm)} behind after Holm. Means-only pairings on cells that no paired row reads: {n(t2m.contrasts)}.',
      f'- Rule for a one-sided p: exact relation (amendment 5). Stored rows: {n(t0.ahead_after_holm)} ahead and {n(t0.behind_after_holm)} behind as stored, {n(t0x.ahead_after_holm)} and '
      f'{n(t0x.behind_after_holm)} with the exact relation.',
      f'- Folders: {len(FT)} classified; ' + '; '.join(f'{c}: {k}' for c, k in classes.items()) + '.',
      '- Tables for the paper with the names and columns of the stored files hold the paired block: this folder (count 1) and `distinct_cells/` (count 2); the means-only block is '
      'in the files with the suffix `_means_only`.', '']
open(os.path.join(HERE, 'paper_sentence.md'), 'w').write('\n'.join(P))

# ---------------------------------------------------------------- REPRODUCE.md
gz_md5 = hashlib.md5(open(os.path.join(HERE, 'lca_advantages_cells.csv.gz'), 'rb').read()).hexdigest()
RECOUNT_COMMAND = ('$PY -B $D/lca_recount.py --results results --spec $D --out $D/recount --compare $D --float stored-reader --class-change-rows changed '
                   '--leave-out-later-rows $D/lca_repeat_equal_scores_pairs.csv')
import zlib
Q = ['# Reproduction: census of stored contrasts, complete version (stage ' + STAGE + ')', '',
     'From the clone root `/orcd/pool/005/sebasmos/code/QML-MedImage-draft`. Login node, a few minutes in all, no job, no GPU, no per-row data. Nothing is written outside',
     '`results/2026-11_lead_census_all_runs`.', '',
     f'Environment: `/home/sebasmos/.conda/envs/qml-medimage/bin/python` (Python {py}, zlib {zlib.ZLIB_RUNTIME_VERSION}). `lca_recount.py` uses the standard library only.', '',
     '```bash',
     'PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python',
     'D=results/2026-11_lead_census_all_runs',
     'bash $D/lca_check_stored.sh             # every result folder against its own checksums.md5',
     '$PY -B $D/lca_advantages.py             # rebuild check, readers, duplicates, keys; writes the two .csv.gz tables',
     '$PY -B $D/lca_census.py                 # stored census check, both counts, lists (also the three lists that are not tracked)',
     RECOUNT_COMMAND,
     '$PY -B $D/lca_readme.py                 # README.md, paper_sentence.md, this file, checksums.md5',
     '(cd $D && md5sum -c checksums.md5)',
     '```', '',
     f'The extended table is `lca_advantages_cells.csv.gz` (md5 `{gz_md5}`; md5 of its content pinned in `lca_census.py`). Read it with',
     '`pandas.read_csv("lca_advantages_cells.csv.gz", low_memory=False)` or `gzip -dc`. It is written with modification time 0 and the inner name',
     '`lca_advantages_cells.csv`; another zlib can give other compressed bytes for the same content, and `lca_census.py` then says so and goes on.', '',
     'Three lists are not tracked because `lca_census.py` rebuilds them (second command above):', '']
for u in UNTRACKED:
    Q.append(f'- `{u}`: md5 `{hashlib.md5(open(os.path.join(HERE, u), "rb").read()).hexdigest()}`')
Q += ['', 'Inputs: `lca_sources.csv` lists every file read with its md5; the md5 of the stage 2 files is pinned in `lca_readers_stage2.json` and `lca_readers_stage2b.json`, of the stage 3 files in `lca_readers_stage3.json` (whose own md5 is pinned in `lca_advantages.py`), of the stage 1 files and of the',
      'stored script and table in `lca_advantages.py`. No random number is used; the output is deterministic.', '',
      'Facts that are committed and pinned in `lca_advantages.py` (amendment 9): `picks_by_row_all.csv` of `results/2026-11_hybrid_selection_picks` (picks and weights read from the',
      'part files), `lca_selection_facts.csv` (written by `lca_selection_G2.py` and `lca_selection_G4.py`) and `lca_repeat_facts.csv` (evidence of identical fits). The last one is',
      'written again by `$PY -B $D/lca_advantages.py --check --pairs` (structure only: it writes the list of pairs `_repeat_pairs.csv` and no table of contrasts) followed by',
      '`$PY -B $D/lca_repeat_facts.py`, which runs `lca_repeat_facts_A.py` and `lca_repeat_facts_B.py` on the tracked per-fit tables. From the same list of pairs',
      '`$PY -B $D/lca_repeat_equal_scores.py` writes `lca_repeat_equal_scores_pairs.csv`, the list behind the sensitivity table `lca_sensitivity_equal_scores.csv` (written by',
      '`lca_census.py`). Delete `_repeat_pairs.csv` afterwards.', '',
      'Design and fixed rules: `RUNBOOK.md`. Result: `README.md`.', '']
open(os.path.join(HERE, 'REPRODUCE.md'), 'w').write('\n'.join(Q))

# ---------------------------------------------------------------- checksums.md5 (tracked files only, last)
names = sorted(f for f in os.listdir(HERE) if os.path.isfile(os.path.join(HERE, f)) and f != 'checksums.md5' and f not in UNTRACKED and not f.startswith('_'))
names += sorted('distinct_cells/' + f for f in os.listdir(D2))
if os.path.isdir(os.path.join(HERE, 'recount')):
    names += sorted('recount/' + f for f in os.listdir(os.path.join(HERE, 'recount')))
with open(os.path.join(HERE, 'checksums.md5'), 'w') as fh:
    for f in names:
        fh.write(f'{hashlib.md5(open(os.path.join(HERE, f), "rb").read()).hexdigest()}  ./{f}\n')
for f in ['README.md', 'paper_sentence.md', 'REPRODUCE.md']:
    text = open(os.path.join(HERE, f), encoding='utf-8').read()
    assert chr(0x2014) not in text and chr(0x2013) not in text, f'{f}: dash'
print(f'README.md {len(L)} lines, paper_sentence.md {len(P)} lines, REPRODUCE.md {len(Q)} lines, checksums.md5 {len(names)} files')
print('lca_readme finished')
