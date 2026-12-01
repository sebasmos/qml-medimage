#!/usr/bin/env python3
"""Stage 2d, group G4: which kernel the selecting and weighting arms of the G4 folders actually used.

Standard library only. Reads tracked tables of the local mirror, writes three files beside this script:
  selection_G4.csv           output 1, one row per (fit set, label, encoder, q, size, arm)
  selection_sources_G4.json  output 2, which census source files and protocols each fit set feeds
  selection_safe_G4.json     output 3, arms that are not at risk, with the reason

Usage: python3 selection_G4.py [TREE]      default TREE = ../lca_tree next to this file
Counts and mean weights only: no score, no difference, nothing about which side is ahead.
"""
import collections
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(HERE), 'lca_tree')
RES = os.path.join(TREE, 'results')

COLS = ['fit_set', 'label', 'encoder', 'q', 'size', 'arm', 'rule_kind', 'members_quantum_or_hybrid', 'members_classical',
        'fits', 'fits_with_a_quantum_member', 'fits_classical_only', 'fits_not_stored',
        'mean_weight_of_the_quantum_members', 'picks', 'stored_in', 'note']
ROWS = []


def rows_of(rel):
    with open(os.path.join(RES, rel), newline='') as fh:
        for r in csv.DictReader(fh):
            yield r


def picks_text(counter):
    return '; '.join(f'{k}: {v}' for k, v in sorted(counter.items(), key=lambda kv: (-kv[1], kv[0])))


def add(**k):
    row = {c: '' for c in COLS}
    row.update(k)
    assert set(row) == set(COLS), set(row) ^ set(COLS)
    assert row['fits'] == row['fits_with_a_quantum_member'] + row['fits_classical_only'] + row['fits_not_stored'], row
    ROWS.append(row)


# ----------------------------------------------------------------------------- q2sar, main design (per-split table)
Q2 = '2026-11_method_q2sar_replication'
Q2LABEL, Q2ENC = 'DYRK1A active (pIC50 >= 6), public ChEMBL', 'none (RDKit descriptors)'
QK = ['RX_chain_r1', 'RY_chain_r1', 'HRZ_chain_r1', 'RX_ring_r1', 'RY_ring_r1', 'RX_chain_r2', 'RY_chain_r2', 'HRZ_ring_r2']
RK = ['rbf_g0.25', 'rbf_g1', 'rbf_g4']
SETS = {'Q8': (QK, []), 'H': (QK, RK)}                      # run_q2sar.py:45  sets = {'Q8': KQ, 'H': {**KQ, **KR}, 'C': KC}
Q2ARMS = [f'{s}_{r}' for s in ('Q8', 'H') for r in ('avg', 'ckaw', 'cka', 'cvsel')]
acc = collections.defaultdict(lambda: dict(fits=0, picks=collections.Counter(), with_q=0, classical=0, unknown=0,
                                           wq_low=0.0, wq_high=0.0, all_listed=0))
for r in rows_of(f'{Q2}/q2sar_all_results.csv'):
    m = r['method']
    if m not in Q2ARMS:
        continue
    sname, rule = m.split('_')
    qmem, cmem = SETS[sname]
    a = acc[(r['mode'], r['angle'], r['leak'], r['q'], m)]
    a['fits'] += 1
    d = r['detail']
    if rule in ('cka', 'cvsel'):                             # run_q2sar.py:64-67  detail = name of the single picked kernel
        if d in qmem:
            a['with_q'] += 1
        elif d in cmem:
            a['classical'] += 1
        else:
            assert d == '', (m, d)
            a['unknown'] += 1
        a['picks'][d if d else '(not stored)'] += 1
    elif rule == 'ckaw':                                     # run_q2sar.py:68-70  detail = JSON of the weights above 0.05, 3 decimals
        w = json.loads(d)
        assert all(k in qmem or k in cmem for k in w), (m, w)
        ql = sum(v for k, v in w.items() if k in qmem)
        cl = sum(v for k, v in w.items() if k in cmem)
        if ql > 0:
            a['with_q'] += 1
        else:
            a['unknown'] += 1                                # every quantum weight is at most 0.05: zero or not cannot be told
        a['wq_low'] += ql
        a['wq_high'] += 1.0 - cl
        a['all_listed'] += int(len(w) == len(qmem) + len(cmem))
    else:                                                    # run_q2sar.py:62-63  uniform average, nothing to store
        assert d == '', (m, d)
        a['with_q'] += 1
for (mode, angle, leak, q, m), a in sorted(acc.items()):
    sname, rule = m.split('_')
    qmem, cmem = SETS[sname]
    n = a['fits']
    base = dict(fit_set='q2sar parts (q2sar_all_results.csv)', label=Q2LABEL, encoder=Q2ENC, q=int(q),
                size=f'{mode} angle={angle} leak={leak}', arm=m, members_quantum_or_hybrid=len(qmem), members_classical=len(cmem),
                fits=n, fits_with_a_quantum_member=a['with_q'], fits_classical_only=a['classical'], fits_not_stored=a['unknown'])
    where = f'census cell "q{q} {mode}", variant "angle={angle} leak={leak}"; fits = random splits. '
    members = '8 fidelity kernels (RX, RY, H+RZ maps; chain or ring; 1 or 2 repetitions)' + (' and 3 RBF kernels (0.25, 1, 4 times the default width)' if cmem else ', no classical member')
    if rule in ('cka', 'cvsel'):
        how = 'highest centred alignment on the training rows' if rule == 'cka' else 'highest 5-fold CV AUC on the training rows'
        add(**base, rule_kind='selects one kernel', picks=picks_text(a['picks']), stored_in=f'{Q2}/q2sar_all_results.csv, column detail',
            note=where + f'Set: {members}. One kernel picked per split by the {how}.')
    elif rule == 'ckaw':
        if cmem:
            mw = f"{a['wq_low'] / n:.4f}"
            extra = (f"Mean weight is a lower bound (sum of the listed quantum weights); the upper bound, one minus the listed classical weights, is {a['wq_high'] / n:.4f}. "
                     f"All {len(qmem) + len(cmem)} members are listed in {a['all_listed']} of {n} splits.")
        else:
            mw = '1.0000'
            extra = 'Every member is a fidelity kernel, so the quantum members carry the whole weight.'
        add(**base, rule_kind='weights the kernels', mean_weight_of_the_quantum_members=mw, stored_in=f'{Q2}/q2sar_all_results.csv, column detail (JSON)',
            note=where + f'Set: {members}. Weights = centred alignment clipped at zero, normalised to sum one; only weights above 0.05 are stored, rounded to 3 decimals. ' + extra)
    else:
        add(**base, rule_kind='plain average', mean_weight_of_the_quantum_members=f'{len(qmem) / (len(qmem) + len(cmem)):.4f}', stored_in='not needed (uniform weights, run_q2sar.py:62-63)',
            note=where + f'Set: {members}. Every member has the same weight in every split.')

# ----------------------------------------------------------------------------- q2sar, follow-up design (no pick or weight stored)
FD = {'QMKL': (['zz', 'pqk'], 3), 'QMKL3': (['zz', 'pqk', 'pqk2'], 3)}       # run_followup_design.py:85,88
fdn = collections.Counter()
for r in rows_of(f'{Q2}/fd_all_results.csv'):
    if r['method'].split('_')[0] in FD and '_' in r['method']:
        fdn[(r['mode'], int(r['q']), r['method'])] += 1
for (mode, q, m), n in sorted(fdn.items()):
    sname, rule = m.split('_')
    qmem, nc = FD[sname]
    base = dict(fit_set='q2sar follow-up parts (fd_all_results.csv)', label=Q2LABEL, encoder=Q2ENC, q=q, size=f'{mode} angle=pi leak=0', arm=m,
                members_quantum_or_hybrid=len(qmem), members_classical=nc, fits=n)
    where = (f'census cell "q{q} {mode}" for q = 4, and the picked-q cells of fd_summary.csv draw on q 4 to 13; variant "angle=pi leak=0"; fits = random splits. '
             f'Set: {", ".join(qmem)} (ZZ fidelity and projected kernels) and 3 RBF kernels. ')
    if rule == 'avg':
        add(**base, rule_kind='plain average', fits_with_a_quantum_member=n, fits_classical_only=0, fits_not_stored=0,
            mean_weight_of_the_quantum_members=f'{len(qmem) / (len(qmem) + nc):.4f}', stored_in='not needed (uniform weights, run_followup_design.py:97)',
            note=where + 'Every member has the same weight in every split.')
    elif rule == 'cka':
        add(**base, rule_kind='selects one kernel', fits_with_a_quantum_member=0, fits_classical_only=0, fits_not_stored=n, stored_in='not stored',
            note=where + 'One kernel picked per split by the highest centred alignment (run_followup_design.py:99-101); the pick is written to no tracked file (fd_all_results.csv and parts_fd have no pick column).')
    else:
        add(**base, rule_kind='weights the kernels', fits_with_a_quantum_member=0, fits_classical_only=0, fits_not_stored=n, stored_in='not stored',
            note=where + 'Weights by non-negative least squares on the centred alignments (run_followup_design.py:42-51), so a member can get weight zero; the weights are written to no tracked file.')

# ----------------------------------------------------------------------------- geometry-guided selection
GG = '2026-11_method_geometry_guided'
QFAM = {'bsp', 'zz', 'hwe', 'proj'}
pool = collections.defaultdict(set)
for r in rows_of(f'{GG}/kernel_scores.csv'):
    assert r['family'] in QFAM
    pool[(r['model'], r['q'], r['seed'])].add(r['kernel'])
assert set(len(v) for v in pool.values()) == {36}
gsel = collections.defaultdict(collections.Counter)
for r in rows_of(f'{GG}/selection.csv'):
    assert r['family'] in QFAM and r['kernel'] in pool[(r['model'], r['q'], r['seed'])]
    gsel[(r['model'], int(r['q']), 'oracle' if r['rule'] == 'oracle' else 'rule_' + r['rule'])][r['kernel']] += 1
gother = collections.Counter()
for r in rows_of(f'{GG}/all_results.csv'):
    if r['method'] in ('null_B', 'null_C', 'random_pick'):
        assert r['kernel'] == ''
        gother[(r['model'], int(r['q']), r['method'])] += 1
GNOTE = {'rule_A': 'Rule A: largest geometric difference among the non-concentrated candidates, training rows only.',
         'rule_B': 'Rule B: smallest model complexity among the non-concentrated candidates with geometric difference at least 1.3, training rows only.',
         'rule_C': 'Rule C: largest alignment on the validation fold.',
         'oracle': 'Bound: the kernel with the largest test F1 of the seed (picked on the test rows).'}
# arm names as the readers of the census write them (amendment 9, point 4: the facts carried the names of the run, so no row met them)
GARM = {'rule_A': 'selected kernel (rule_A)', 'rule_B': 'selected kernel (rule_B)', 'rule_C': 'selected kernel (rule_C)',
        'oracle': 'oracle kernel (picked on test F1)', 'null_B': 'selected kernel (null_B, rule B under permuted labels)',
        'null_C': 'selected kernel (null_C, rule C under permuted labels)', 'random_pick': 'random pick (mean over the 36 candidate kernels)'}
POOLTXT = 'Pool: 36 quantum kernels per seed (fidelity kernels of BSP, ZZ and hardware-efficient maps and a projected BSP kernel, each at 4 bandwidths), no classical kernel. '
for (model, q, arm), c in sorted(gsel.items()):
    n = sum(c.values())
    add(fit_set='geometry selection.csv', label='insurance', encoder=model, q=q, size='full', arm=GARM[arm], rule_kind='selects one kernel',
        members_quantum_or_hybrid=36, members_classical=0, fits=n, fits_with_a_quantum_member=n, fits_classical_only=0, fits_not_stored=0,
        picks=picks_text(c), stored_in=f'{GG}/selection.csv, columns kernel and family (rule {arm.replace("rule_", "")})',
        note=POOLTXT + GNOTE[arm] + ' Fits = seeds (q 16 has seeds 0 to 4). Census cell "q' + str(q) + '".')
for (model, q, arm), n in sorted(gother.items()):
    if arm == 'random_pick':
        add(fit_set='geometry all_results.csv', label='insurance', encoder=model, q=q, size='full', arm=GARM[arm], rule_kind='plain average',
            members_quantum_or_hybrid=36, members_classical=0, fits=n, fits_with_a_quantum_member=n, fits_classical_only=0, fits_not_stored=0,
            mean_weight_of_the_quantum_members='1.0000', stored_in=f'{GG}/kernel_scores.csv (one row per candidate kernel and seed)',
            note=POOLTXT + 'Not one fitted model: the per-seed value is the plain mean of the test F1 of the 36 separate SVMs (run.py:239). Fits = seeds.')
    else:
        add(fit_set='geometry all_results.csv', label='insurance', encoder=model, q=q, size='full', arm=GARM[arm], rule_kind='selects one kernel',
            members_quantum_or_hybrid=36, members_classical=0, fits=n, fits_with_a_quantum_member=n, fits_classical_only=0, fits_not_stored=0,
            picks='(pick not stored)', stored_in='pick not stored (column kernel of all_results.csv is empty for this arm)',
            note=POOLTXT + f'Control: rule {arm[-1]} applied under permuted labels, 5 permutations per seed, the per-seed value is their mean (run.py:206-212, 244). The picked kernels are written to no tracked file, but every candidate is a quantum kernel, so each pick is quantum by construction. Fits = seeds.')

# ----------------------------------------------------------------------------- stacking: logistic stack with one quantum kernel SVM member
ST = '2026-11_method_stacking_diversity'
stn = collections.Counter()
for r in rows_of(f'{ST}/all_results.csv'):
    if r['method'] in ('stack_q1', 'stack_q025'):
        stn[(r['model'], int(r['q']), r['method'])] += 1
for (model, q, arm), n in sorted(stn.items()):
    qmember = 'qsvm_b1' if arm == 'stack_q1' else 'qsvm_b025'
    add(fit_set='stacking all_results.csv', label='insurance', encoder=model, q=q, size='full', arm=arm, rule_kind='weights the kernels',
        members_quantum_or_hybrid=1, members_classical=3, fits=n, fits_with_a_quantum_member=0, fits_classical_only=0, fits_not_stored=n, stored_in='not stored',
        note=f'Logistic regression (C = 1, balanced) on the standardised out-of-fold decision values of svm_linear, svm_rbf, logreg and {qmember} (run.py:36-39, 111-116): it weights MODELS, not kernels. '
             'The coefficients are written to no tracked file (all_results.csv holds metrics only, the logs hold scores only), so whether the quantum member has a non-zero coefficient is not stored. Fits = seeds.')

# ----------------------------------------------------------------------------- reopened dead ends: bandwidth of the projected kernel picked by CV
RO = '2026-11_method_reopen_dead_ends'
rsel = collections.defaultdict(collections.Counter)
for r in rows_of(f'{RO}/all_results.csv'):
    if r['variant'] in ('projZ_cv', 'projZ_cv_old'):
        rsel[(r['model'], int(r['q']), r['variant'])][f"projZ_g{r['gamma'].rstrip('0').rstrip('.') if '.' in r['gamma'] else r['gamma']}"] += 1
for (model, q, arm), c in sorted(rsel.items()):
    n = sum(c.values())
    grid = 9 if arm == 'projZ_cv' else 5
    add(fit_set='reopen all_results.csv', label='insurance', encoder=model, q=q, size='full', arm=arm, rule_kind='selects one kernel',
        members_quantum_or_hybrid=grid, members_classical=0, fits=n, fits_with_a_quantum_member=n, fits_classical_only=0, fits_not_stored=0,
        picks=picks_text(c), stored_in=f'{RO}/all_results.csv, column gamma',
        note=f'Set: the projected kernel on Pauli-Z expectations at {grid} bandwidths ({"extended grid 0.5 to 200" if grid == 9 else "planned grid 0.5 to 10"}), no classical member; '
             'the bandwidth is picked per seed by 5-fold CV F1 on the training rows (run.py:133-144). Fits = seeds. Census cell "q' + str(q) + '".')

with open(os.path.join(HERE, 'selection_G4.csv'), 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=COLS)
    w.writeheader()
    w.writerows(ROWS)

# ============================================================================= output 2
SOURCES = [
    {'source_file': f'{Q2}/q2sar_summary.csv', 'protocol_starts_with': '', 'fit_set': 'q2sar parts (q2sar_all_results.csv)',
     'readers': ['G4-15', 'G4-16', 'G4-17', 'G4-M49', 'G4-M50', 'G4-M51'],
     'how': 'run_q2sar.py:113-129 concatenates parts/res_*.csv into q2sar_all_results.csv and averages every method over the splits of one (mode, q, leak, angle).',
     'cell_to_q': 'cell "q4 {mode}" is q 4 and names the mode; the variant "angle={angle} leak={leak}" (also the tail of the protocol) names the rest; together they are the size text "{mode} angle={angle} leak={leak}" of output 1.'},
    {'source_file': f'{Q2}/fd_summary.csv', 'protocol_starts_with': '200 random stratified splits/q fixed at 4', 'fit_set': 'q2sar follow-up parts (fd_all_results.csv)',
     'readers': ['G4-M40', 'G4-M41'],
     'how': 'run_followup_design.py:131-153 concatenates parts_fd/fd*_*.csv into fd_all_results.csv; column auc_q4 is the mean over the 200 splits at q = 4.',
     'cell_to_q': 'cell "q4 {mode}" is q 4; size text "{mode} angle=pi leak=0".'},
    {'source_file': f'{Q2}/fd_summary.csv', 'protocol_starts_with': '200 random stratified splits/q picked per split and per model on the test score', 'fit_set': 'q2sar follow-up parts (fd_all_results.csv)',
     'readers': ['G4-M43', 'G4-M44'],
     'how': 'run_followup_design.py:147-153: column auc_best_q_on_test takes, for every split, the largest test AUC over q = 4 to 13.',
     'cell_to_q': 'cell "q picked per split on the test score among 4 to 13 ({mode})" pools q 4 to 13: every row of output 1 with that mode and arm feeds it, and which q a split used is not stored.'},
    {'source_file': f'{Q2}/fd_summary.csv', 'protocol_starts_with': '200 random stratified splits/q picked per split and per model by 5-fold CV', 'fit_set': 'q2sar follow-up parts (fd_all_results.csv)',
     'readers': ['G4-M46', 'G4-M47'],
     'how': 'run_followup_design.py:147-153: column auc_q_by_cv takes, for every split, the test AUC at the q with the largest CV AUC (column cv_auc of fd_all_results.csv).',
     'cell_to_q': 'cell "q picked per split by cross-validation among 4 to 13 ({mode})" pools q 4 to 13: every row of output 1 with that mode and arm feeds it; the picked q can be recomputed from cv_auc.'},
    {'source_file': f'{GG}/paired_stats.csv', 'protocol_starts_with': 'seeds 0 to 9', 'fit_set': 'geometry selection.csv',
     'readers': ['G4-12'],
     'how': 'run.py:225-246 turns the selected kernel of every (encoder, q, seed, rule) into one all_results.csv row; run.py:262-277 pairs the rule arms with the copied rerun_v2 rows.',
     'cell_to_q': 'cell "q{q}" is q; arm "selected kernel (rule_A)" is arm rule_A of output 1.'},
    {'source_file': f'{GG}/comparison.csv', 'protocol_starts_with': 'seeds 0 to 9', 'fit_set': 'geometry selection.csv (rule_A, rule_B, rule_C, oracle) and geometry all_results.csv (null_B, null_C, random_pick)',
     'readers': ['G4-M01 to G4-M21'],
     'how': 'run.py:262-267 writes the mean over seeds of every method of all_results.csv as one column per method.',
     'cell_to_q': 'cell "q{q}" is q; the stored-line readers G4-M22 to G4-M24 of this file read the untrained reference arm, which selects nothing.'},
    {'source_file': f'{ST}/comparison.csv', 'protocol_starts_with': 'seeds 0 to 9', 'fit_set': 'stacking all_results.csv',
     'readers': ['G4-22'],
     'how': 'run.py:111-118 fits the meta-learner per seed and writes its metrics; run.py:144-151 pairs stack_q1 and stack_q025 with stack_cl over the seeds.',
     'cell_to_q': 'cell "q{q}" is q.'},
    {'source_file': f'{RO}/comparison.csv', 'protocol_starts_with': 'seeds 0 to 9', 'fit_set': 'reopen all_results.csv',
     'readers': ['G4-18', 'G4-19'],
     'how': 'run.py:250-277 aggregates the per-seed rows of all_results.csv per (encoder, q, variant); only the variants projZ_cv and projZ_cv_old pick among kernels.',
     'cell_to_q': 'cell "q{q}" is q (variant text "{q} PCA features").'},
]
with open(os.path.join(HERE, 'selection_sources_G4.json'), 'w') as fh:
    json.dump(SOURCES, fh, indent=1)

# ============================================================================= output 3
SAFE = [
    {'file': f'{Q2}/q2sar_summary.csv', 'arms': ['Q8_avg', 'Q8_ckaw', 'Q8_cka', 'Q8_cvsel'], 'kind': 'quantum members only',
     'reason': 'the set Q8 holds the 8 fidelity kernels and no classical kernel (run_q2sar.py:45); every pick and every weight is on a fidelity kernel (counted in output 1).'},
    {'file': f'{Q2}/q2sar_summary.csv', 'arms': ['H_avg'], 'kind': 'plain average with quantum members',
     'reason': 'uniform average of 8 fidelity and 3 RBF kernels: the fidelity kernels carry 8/11 of the weight in every split.'},
    {'file': f'{Q2}/q2sar_summary.csv', 'arms': ['k_RX_chain_r1', 'k_RX_chain_r2', 'k_RX_ring_r1', 'k_RY_chain_r1', 'k_RY_chain_r2', 'k_RY_ring_r1', 'k_HRZ_chain_r1', 'k_HRZ_ring_r2'], 'kind': 'single kernel',
     'reason': 'one fixed fidelity kernel per arm, no pick.'},
    {'file': f'{Q2}/fd_summary.csv', 'arms': ['zz', 'pqk', 'pqk2'], 'kind': 'single kernel', 'reason': 'one fixed quantum kernel per arm (ZZ fidelity, projected one-qubit, projected two-qubit).'},
    {'file': f'{Q2}/fd_summary.csv', 'arms': ['QMKL_avg', 'QMKL3_avg'], 'kind': 'plain average with quantum members',
     'reason': 'uniform average: the quantum kernels carry 2/5 (QMKL) and 3/6 (QMKL3) of the weight in every split.'},
    {'file': f'{Q2}/fd_summary.csv', 'arms': ['QMKL_cka', 'QMKL3_cka', 'QMKL_alignf', 'QMKL3_alignf'], 'kind': 'not stored',
     'reason': 'not stored: neither the picked kernel nor the weights are written to a tracked file, and the sets hold 3 RBF kernels, so these arms ARE at risk and cannot be resolved from the mirror.'},
    {'file': f'{GG}/paired_stats.csv and comparison.csv', 'arms': ['rule_A', 'rule_B', 'rule_C', 'oracle', 'null_B', 'null_C', 'random_pick'], 'kind': 'quantum members only',
     'reason': 'the pool is 36 quantum kernels per seed (fidelity and projected), no classical kernel (kernel_scores.csv, column family); picks of the rules and of the oracle are in selection.csv, picks of the two permuted-label controls are not stored but are quantum by construction.'},
    {'file': f'{ST}/comparison.csv', 'arms': ['stack_q1', 'stack_q025'], 'kind': 'not stored',
     'reason': 'not stored: the coefficients of the logistic stack are written to no tracked file; the stack weights four models, one of them a quantum kernel SVM.'},
    {'file': f'{RO}/comparison.csv', 'arms': ['projZ_cv', 'projZ_cv_old'], 'kind': 'quantum members only',
     'reason': 'the pick is a bandwidth of one projected quantum kernel (column gamma of all_results.csv); no classical member.'},
    {'file': '2026-11_method_data_matched_entanglement/comparison.csv', 'arms': ['G1', 'G2', 'G3', 'G4', 'G5'], 'kind': 'single kernel',
     'reason': 'one fidelity kernel per fit; G1 and G2 choose the entangling graph of a quantum circuit from training data, G3 is the per-seed mean score of 5 random-tree circuits; no classical member anywhere.'},
    {'file': '2026-11_method_encoding_range/comparison.csv', 'arms': ['family means E3, E4, E6'], 'kind': 'quantum members only',
     'reason': 'the family row is the per-seed mean score over the fidelity-kernel variants of the family; no classical member (the best-of-four pick of that table is on the classical side).'},
    {'file': '2026-11_method_trained_kernel/comparison.csv', 'arms': ['qsvm_trained'], 'kind': 'single kernel',
     'reason': 'one trained fidelity kernel per seed; the only choice is the learning rate of the same circuit (column lr_selected of kernel_diagnostics.csv).'},
    {'file': '2026-11_method_interpretability/contrasts.csv and auc_cells.csv', 'arms': ['quantum', 'nocx', 'pqk_rbf'], 'kind': 'single kernel',
     'reason': 'one quantum kernel per fit; only bandwidth and C are tuned inside one kernel family.'},
    {'file': '2026-11_method_equivalence/equivalence_by_cell.csv (set r1)', 'arms': ['qsvm_bal', 'qsvm_bal_b0.25'], 'kind': 'single kernel',
     'reason': 'fixed fidelity kernels; the best_cv and best_test picks of that table are on the classical side.'},
]
with open(os.path.join(HERE, 'selection_safe_G4.json'), 'w') as fh:
    json.dump(SAFE, fh, indent=1)

by = collections.Counter(r['fit_set'] for r in ROWS)
print('rows', len(ROWS), dict(by))
print('sources', len(SOURCES), 'safe', len(SAFE))
