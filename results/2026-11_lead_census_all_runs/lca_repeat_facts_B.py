#!/usr/bin/env python3
"""
repeat_facts_B.py: evidence, from tracked tables only, of whether two rows of one census reader that have the
same cell key, the same number of seeds and the same difference are the same fits.

  python3 -I repeat_facts_B.py TREE PAIRS OUT

TREE   folder that holds results/ (the mirror of the tracked tables, or the repository root)
PAIRS  the candidate pairs (_repeat_pairs.csv, 18 columns)
OUT    CSV written here: one line per pair of the readers of block B, the 18 columns unchanged, then
       picks_stored, same_picks_in_every_seed, seeds_with_another_pick, side_that_differs, what_the_pair_is,
       stored_in, note

Standard library only.  Nothing is read outside TREE and PAIRS.  No difference, sign, score or p value is written:
only which grid point or candidate was picked, and counts of fits whose picks, test scores or stored statistics
are equal in the two rows.

For every pair the script finds (1) the two rows of the reader's own table and (2) the fits behind them in the
per-fit table of the folder.  It stops with an error if a pair cannot be mapped: a name that the reader does not
write, a row that is missing, a number of seeds that is not the one of the pair, or two table rows whose
differences are not equal to 1e-9 (which would mean the mapping is wrong).

Rule applied (decision of the owner): a row repeats an earlier row only if it is the same fits, that is the same
picks in every seed on both sides where picks are stored.  The column same_picks_in_every_seed answers that.  The
note adds, where the per-fit table stores them, in how many fits the test scores of the two rows are equal: two
grid points can give the same score in every fit and are still two picks.  Where no pick is stored (or none
exists) picks_stored is "no" and the numeric rule stands with its limit.

Readers of block B, their table and where their picks are (script lines in the header of each handler):
  G6-01              2026-11_favourable_regime/cells.csv                    picks: per_seed.csv of the folder
  G6-02              2026-11_favourable_regime_widegrid/cells.csv           picks: per_seed.csv of the folder
  G6-03              2026-11_favourable_regime_widegrid/map_level.csv       picks: per_seed.csv of the folder
  G6-04              2026-11_favourable_regime_widegrid2/map_level.csv      picks: per_seed.csv of the folder
  G6-M29             2026-11_favourable_regime_comparators/arm_means.csv    picks: per_seed.csv of the folder
  G6-10              2026-11_favourable_regime_comparators_mlp/contrasts.csv     picks: per_seed.csv of the folder
  G6-M30 to G6-M33   2026-11_favourable_regime_comparators_mlp/stage_means.csv   picks: per_seed.csv of the folder
  S1:2026-11_scale_v3_widegrid/paired_tests_wide.csv                        picks: picks_by_stage.csv, wide_rule.csv
  G7-M01, G7-M03     2026-11_trained_circuit_t07d/t07d_A_means.csv, t07d_B_means.csv   picks: parts_stageA/res_*.csv
  G2-24              2026-11_method_hybrid_kernels_pqk/e1_contrasts.csv     no tracked pick
  G2-M18 to G2-M21   2026-11_method_mnist_fmnist/out_nv/nv_results_q*.csv   no pick exists (one kernel from two codes)
  G4-M39 to G4-M44   2026-11_method_q2sar_replication/fd_summary.csv        no pick exists (two names of one formula)
  G4-M48 to G4-M51   2026-11_method_q2sar_replication/q2sar_summary.csv     no pick exists (two names of one formula)
"""
import csv
import json
import os
import re
import sys

PAIR_COLS = ['reader', 'declared_same_fits_within', 'means_only', 'same_seed_set', 'seed_set', 'seed_set_of_the_earlier_row', 'n_seeds',
             'source_file', 'protocol', 'data_or_label', 'encoder', 'cell', 'quantum_arm', 'comparator', 'metric',
             'protocol_of_the_earlier_row', 'quantum_arm_of_the_earlier_row', 'comparator_of_the_earlier_row']
FACT_COLS = ['picks_stored', 'same_picks_in_every_seed', 'seeds_with_another_pick', 'side_that_differs', 'what_the_pair_is', 'stored_in', 'note']

FR = '2026-11_favourable_regime'
WG, WG2, CMP, MLP = FR + '_widegrid', FR + '_widegrid2', FR + '_comparators', FR + '_comparators_mlp'
SCALE = '2026-11_scale_v3_widegrid'
E1 = '2026-11_method_hybrid_kernels_pqk'
NV = '2026-11_method_mnist_fmnist'
Q2 = '2026-11_method_q2sar_replication'
T07 = '2026-11_trained_circuit_t07d'
S1_SCALE = 'S1:2026-11_scale_v3_widegrid/paired_tests_wide.csv'

SOURCE = {'G6-01': FR + '/cells.csv', 'G6-02': WG + '/cells.csv', 'G6-03': WG + '/map_level.csv', 'G6-04': WG2 + '/map_level.csv',
          'G6-10': MLP + '/contrasts.csv', 'G6-M29': CMP + '/arm_means.csv', 'G6-M30': MLP + '/stage_means.csv',
          'G6-M31': MLP + '/stage_means.csv', 'G6-M32': MLP + '/stage_means.csv', 'G6-M33': MLP + '/stage_means.csv',
          S1_SCALE: SCALE + '/paired_tests_wide.csv', 'G2-24': E1 + '/e1_contrasts.csv',
          'G2-M18': NV + '/out_nv/nv_results_q128.csv', 'G2-M19': NV + '/out_nv/nv_results_q128.csv',
          'G2-M20': NV + '/out_nv/nv_results_q784.csv', 'G2-M21': NV + '/out_nv/nv_results_q784.csv',
          'G4-M39': Q2 + '/fd_summary.csv', 'G4-M40': Q2 + '/fd_summary.csv', 'G4-M41': Q2 + '/fd_summary.csv',
          'G4-M42': Q2 + '/fd_summary.csv', 'G4-M43': Q2 + '/fd_summary.csv', 'G4-M44': Q2 + '/fd_summary.csv',
          'G4-M48': Q2 + '/q2sar_summary.csv', 'G4-M49': Q2 + '/q2sar_summary.csv', 'G4-M50': Q2 + '/q2sar_summary.csv',
          'G4-M51': Q2 + '/q2sar_summary.csv', 'G7-M01': T07 + '/t07d_A_means.csv', 'G7-M03': T07 + '/t07d_B_means.csv'}
# readers handled together, in this order, so that one per-fit table is in memory at a time
GROUPS = [('fr', ['G6-01']), ('wg_cells', ['G6-02']), ('wg_maps', ['G6-03']), ('wg2', ['G6-04']), ('cmp', ['G6-M29']),
          ('mlp_contrasts', ['G6-10']), ('mlp_means', ['G6-M30', 'G6-M31', 'G6-M32', 'G6-M33']), ('scale', [S1_SCALE]),
          ('t07_A', ['G7-M01']), ('t07_B', ['G7-M03']), ('e1', ['G2-24']), ('nv', ['G2-M18', 'G2-M19', 'G2-M20', 'G2-M21']),
          ('fd', ['G4-M39', 'G4-M40', 'G4-M41', 'G4-M42', 'G4-M43', 'G4-M44']), ('q2', ['G4-M48', 'G4-M49', 'G4-M50', 'G4-M51'])]

B10 = 'best classical model (10 candidates, CV pick)'
B5 = 'best classical model (5 candidates on the PCA features, CV pick)'
B10O = 'best classical model (10 candidates, oracle pick on the test rows)'
B15 = 'best classical model (15 candidates of the comparators run, CV pick)'
T_RBF, T_LIN = 'tuned RBF SVM', 'tuned linear SVM'
Q_T, Q_C1, Q_KRR = 'quantum SVM, tuned', 'quantum SVM at C = 1', 'quantum kernel ridge, tuned'
METRIC = {'accuracy': 'acc', 'balanced_accuracy': 'bacc', 'f1': 'f1', 'auc': 'auc'}
ALL_M = ['acc', 'bacc', 'f1', 'auc']
Q_ALL = [4, 6, 8, 11, 16]
STATS = ['delta_sd', 'wins', 'ties', 'losses', 'p_two_sided']
TREE = None


class Unmapped(Exception):
    pass


def stop(pair, why):
    raise Unmapped('repeat_facts_B: a pair of reader %s cannot be mapped to its table rows: %s | %s'
                   % (pair['reader'], why, json.dumps({k: pair[k] for k in PAIR_COLS if k != 'reader'})))


def read_rows(rel, keep=None):
    p = os.path.join(TREE, 'results', *rel.split('/'))
    if not os.path.isfile(p):
        raise Unmapped('repeat_facts_B: tracked table missing under TREE: results/' + rel)
    with open(p, newline='') as f:
        r = csv.DictReader(f)
        if keep is not None:
            missing = [c for c in keep if c not in r.fieldnames]
            if missing:
                raise Unmapped('repeat_facts_B: columns %s missing in results/%s' % (missing, rel))
        for row in r:
            yield row if keep is None else {c: row[c] for c in keep}


def num(x):
    """Canonical text of a number (1000 and 1000.0 are one pick); other text unchanged."""
    x = str(x).strip()
    try:
        return repr(float(x))
    except ValueError:
        return x


def seeds_of(pair, text):
    for tail, code, seeds in (('seeds 0 to 19 pooled', 's0-19', range(20)), ('seeds 0 to 19', 's0-19', range(20)),
                              ('seeds 10 to 19', 's10-19', range(10, 20)), ('seeds 0 to 9', 's0-9', range(10))):
        if text.endswith(tail):
            return code, list(seeds)
    stop(pair, 'no seed set at the end of the protocol "%s"' % text)


def one_seed_set(pair):
    a, b = seeds_of(pair, pair['protocol']), seeds_of(pair, pair['protocol_of_the_earlier_row'])
    if a != b:
        stop(pair, 'the two protocols name two seed sets')
    return a


def qs_of(pair):
    c = pair['cell']
    if c == 'mean over q 4 to 16':
        return list(Q_ALL), True
    m = re.match(r'^q(\d+)$', c)
    if not m:
        stop(pair, 'cell "%s" is neither q<number> nor the mean over q' % c)
    return [int(m.group(1))], False


def label_map(pair):
    m = re.match(r'^engineered (\S+) label, map (\S+)$', pair['data_or_label'])
    if not m:
        stop(pair, 'label "%s" is not "engineered <label> label, map <map>"' % pair['data_or_label'])
    return m.group(1), m.group(2)


def check_n(pair, n_found, what='seeds in the per-fit table'):
    if n_found != int(float(pair['n_seeds'])):
        stop(pair, '%d %s, the pair says n_seeds = %s' % (n_found, what, pair['n_seeds']))


def same_cell(x, y):
    if x == y:
        return True
    try:
        return abs(float(x) - float(y)) <= 1e-12
    except ValueError:
        return False


def table_rows(pair, T, keys, ncol=None):
    rows = []
    for k in keys:
        if k not in T:
            stop(pair, 'no row of the table of the reader for %s' % (k,))
        rows.append(T[k])
        if ncol is not None:
            check_n(pair, int(float(T[k][ncol])), 'seeds in column %s of the table row' % ncol)
    return rows


def table_text(pair, da, db, a=None, b=None, stats=None):
    """da, db: the differences of the two table rows (never written).  Returns the sentence for the note."""
    if abs(da - db) > 1e-9:
        stop(pair, 'the two table rows found do not have the same difference to 1e-9')
    if not stats:
        return 'both table rows found and their differences agree; the table stores means only, no other statistic'
    ne = [c for c in stats if not same_cell(a[c], b[c])]
    if ne:
        return 'the two table rows differ in ' + ', '.join(ne) + ', so the values of the seeds are not all the same'
    return 'the other stored statistics of the two table rows (' + ', '.join(stats) + ') are equal'


def show(i):
    return ' '.join(str(x) for x in i) if isinstance(i, tuple) else str(i)


def score_text(eq, n, metrics):
    """Sentence on the test scores of the fits behind the two rows (counts only, no value).  eq = [quantum, classical, quantum all, classical all]."""
    return ('test score of each fit equal in the two rows: quantum side %d of %d fits, classical side %d of %d fits; every stored test metric of the fit (%s) equal: '
            'quantum side %d of %d, classical side %d of %d' % (eq[0], n, eq[1], n, ', '.join(metrics), eq[2], n, eq[3], n))


def all_close(x, y):
    return all(abs(a - b) <= 1e-12 for a, b in zip(x, y))


def from_units(units, id_q, id_c, pooled, what_same, what_other, stored_in, extra=(), score=None, metrics=()):
    """units: list of (q, seed, row).  id_q, id_c: functions (row, side) -> hashable pick; side 0 = the row, 1 = the earlier row.
    score: optional function (row, side) -> (quantum score, classical score, all quantum scores, all classical scores) of the fit on
    the test rows; they are compared between the two rows and never written."""
    dq, dc, det = set(), set(), []
    eq = [0, 0, 0, 0]
    for q, s, r in units:
        a, b = id_q(r, 0), id_q(r, 1)
        c, d = id_c(r, 0), id_c(r, 1)
        if score is not None:
            x, y = score(r, 0), score(r, 1)
            eq[0] += abs(x[0] - y[0]) <= 1e-12
            eq[1] += abs(x[1] - y[1]) <= 1e-12
            eq[2] += all_close(x[2], y[2])
            eq[3] += all_close(x[3], y[3])
        if a != b or c != d:
            parts = []
            if a != b:
                dq.add(s)
                parts.append('quantum %s / %s' % (show(a), show(b)))
            if c != d:
                dc.add(s)
                parts.append('classical %s / %s' % (show(c), show(d)))
            det.append(('q%s ' % q if pooled else '') + 'seed %s: ' % s + ', '.join(parts))
    seeds = sorted(dq | dc)
    same = not seeds
    note = '%d fits compared (%d seeds%s)' % (len(units), len(set(s for _, s, _ in units)), ' x %d q' % len(set(q for q, _, _ in units)) if pooled else '')
    if det:
        note += '; another pick (row / earlier row) in ' + '; '.join(det[:6]) + ('; and %d more fits' % (len(det) - 6) if len(det) > 6 else '')
    if score is not None:
        note += '; ' + score_text(eq, len(units), metrics)
    for e in extra:
        if e:
            note += '; ' + e
    return {'picks_stored': 'yes', 'same_picks_in_every_seed': 'yes' if same else 'no', 'seeds_with_another_pick': ' '.join(str(s) for s in seeds),
            'side_that_differs': '' if same else 'both' if dq and dc else 'quantum' if dq else 'classical',
            'what_the_pair_is': what_same if same else what_other, 'stored_in': stored_in, 'note': note}


def no_pick(what, stored_in, note):
    return {'picks_stored': 'no', 'same_picks_in_every_seed': '', 'seeds_with_another_pick': '', 'side_that_differs': '',
            'what_the_pair_is': what, 'stored_in': stored_in, 'note': note}


# ------------------------------------------------------------------------------------------------- G6-01
# fv_run.py:210-218 and 289-295: the pick of a best set is one of the tuned candidates of the unit and its scores are
# copied from that candidate, so the same pick string is the same fit.  fv_aggregate.py:115 drops degenerate units.
FR_COMP = {B10: ('pick', 'bestpooled_pick', 'bestpooled'), B5: ('pick', 'bestpca_pick', 'bestpca'), B10O: ('pick', 'bestpooled_oracle_pick', 'bestpooled_oracle'),
           T_RBF: ('model', 'pca:svm_rbf', 'rbf_tuned'), T_LIN: ('model', 'lin_tuned (liblinear)', 'lin_tuned'),
           'RBF SVM at C = 1': ('model', 'rbf_c1 (precomputed RBF kernel)', 'rbf_c1'), 'linear SVM at C = 1': ('model', 'lin_c1 (precomputed linear kernel)', 'lin_c1')}
FR_ARM = {Q_T: 'q_tuned', Q_C1: 'q_c1'}


FR_SCORE = {'bestpooled': 'bestpooled', 'bestpca': 'bestpca', 'bestpooled_oracle': 'bestpooled_oracle', 'rbf_tuned': 'pca_svm_rbf', 'lin_tuned': 'lin_tuned',
            'rbf_c1': 'rbf_c1', 'lin_c1': 'lin_c1', 'q_tuned': 'q_tuned', 'q_c1': 'q_c1'}     # arm of cells.csv -> column prefix of per_seed.csv (fv_aggregate.py:29-31)


def load_fr():
    keep = ['model', 'variant', 'q', 'seed', 'label', 'degenerate', 'q_tuned_C', 'bestpca_pick', 'bestpooled_pick', 'bestpooled_oracle_pick']
    keep += ['%s_%s' % (p, m) for p in sorted(set(FR_SCORE.values())) for m in ('acc', 'bacc', 'f1', 'auc')]
    P = {(r['label'], r['model'], r['variant'], int(r['q']), int(r['seed'])): r for r in read_rows(FR + '/per_seed.csv', keep)}
    keep = ['seedset', 'label', 'model', 'variant', 'q', 'quantum_arm', 'comparator', 'metric', 'n_seeds', 'delta_mean'] + STATS
    T = {(r['seedset'], r['label'], r['model'], r['variant'], int(r['q']), r['quantum_arm'], r['comparator'], r['metric']): r for r in read_rows(FR + '/cells.csv', keep)}
    return P, T


def h_fr(pair, PT):
    P, T = PT
    lab, var = label_map(pair)
    qs, pooled = qs_of(pair)
    if pooled:
        stop(pair, 'G6-01 reads per-q rows only')
    for t in (pair['protocol'], pair['protocol_of_the_earlier_row']):
        if not re.match(r'^original run, seeds ', t):
            stop(pair, 'protocol "%s" is not of the original run' % t)
    code, seeds = one_seed_set(pair)
    comps, quants = (pair['comparator'], pair['comparator_of_the_earlier_row']), (pair['quantum_arm'], pair['quantum_arm_of_the_earlier_row'])
    if any(c not in FR_COMP for c in comps) or any(a not in FR_ARM for a in quants) or pair['metric'] not in METRIC:
        stop(pair, 'arm, comparator or metric unknown to the reader')
    a, b = table_rows(pair, T, [(code, lab, pair['encoder'], var, qs[0], FR_ARM[quants[i]], FR_COMP[comps[i]][2], METRIC[pair['metric']]) for i in (0, 1)], 'n_seeds')
    tb = table_text(pair, float(a['delta_mean']), float(b['delta_mean']), a, b, STATS)
    units = []
    for s in seeds:
        r = P.get((lab, pair['encoder'], var, qs[0], s))
        if r is None:
            stop(pair, 'no row of per_seed.csv for seed %d' % s)
        if float(r['degenerate']) != 0:
            continue
        units.append((qs[0], s, r))
    check_n(pair, len(units))

    def id_q(r, side):
        return ('C', num(r['q_tuned_C'])) if quants[side] == Q_T else ('C', num(1))

    def id_c(r, side):
        kind, v, _ = FR_COMP[comps[side]]
        if kind == 'model':
            return v
        if not r[v]:
            stop(pair, 'column %s is empty for a fit of the pair' % v)
        return r[v]
    names, kinds = set(comps), set(FR_COMP[c][0] for c in comps)
    if comps[0] == comps[1]:
        base = 'two quantum arms against one comparator'
    elif names == {B5, B10}:
        base = 'two candidate sets (5 on the PCA features, 10 on both feature sets)'
    elif names == {B10O, B10}:
        base = 'two ways of picking among the same 10 candidates (test rows, CV)'
    elif names == {B10O, B5}:
        base = 'pick on the test rows among 10 candidates and CV pick among the 5 PCA candidates'
    elif kinds == {'model'}:
        base = 'two different models'
    else:
        base = 'a best set and a single model'
    two_models = kinds == {'model'} and comps[0] != comps[1]
    cols = sorted(set(FR_COMP[c][1] for c in comps if FR_COMP[c][0] == 'pick') | ({'q_tuned_C'} if quants[0] != quants[1] else set()))
    mc = METRIC[pair['metric']]

    def score(r, side):
        pq, pc = FR_SCORE[FR_ARM[quants[side]]], FR_SCORE[FR_COMP[comps[side]][2]]
        return (float(r['%s_%s' % (pq, mc)]), float(r['%s_%s' % (pc, mc)]),
                [float(r['%s_%s' % (pq, m)]) for m in ALL_M], [float(r['%s_%s' % (pc, m)]) for m in ALL_M])
    return from_units(units, id_q, id_c, False,
                      'two different models, equal numbers' if two_models else base + ': the same picked candidate in every seed, one fit read twice',
                      'two different models, equal numbers' if two_models else base + ': another picked candidate in some seeds, equal means',
                      FR + '/per_seed.csv: ' + ', '.join(cols), [tb], score, ALL_M)


# ------------------------------------------------------------------------------------------------- G6-02, G6-03, G6-04
# wg_run.py:151-165 and 183-211 (wg2_run.py:158-171 and 195-222): every stage is read from one cross-validation; the
# test rows are scored once per distinct pick (fin[C], fin[i]), so two stages with the same picked grid point are one fit.
# wg_aggregate.py:112-125 (wg2_aggregate.py:92-105): best classical model per stage; random forest, gradient boosting and
# perceptron candidates are the stored scores of the original run at every stage.
STORED_CAND = ['pca:rf', 'pca:hgb', 'pca:mlp', 'full:rf', 'full:hgb', 'full:mlp']
WG_ARMS = ['q_C', 'rbf_C', 'rbf_gamma', 'lin_C', 'pca_logreg_C', 'full_rbf_C', 'full_rbf_gamma', 'full_logreg_C', 'bestpooled_pick']
WG_COMP = {T_RBF: 'rbf_tuned', T_LIN: 'lin_tuned', B10: 'bestpooled'}


WG_SCORE = {T_RBF: 'rbf', T_LIN: 'lin', B10: 'bestpooled'}          # comparator -> column prefix k<stage>_<prefix>_<metric> of per_seed.csv (wg_aggregate.py:29)


def load_wg(folder, stages, table, per_q):
    keep = ['model', 'variant', 'q', 'seed', 'degenerate'] + ['k%d_%s' % (k, a) for k in stages for a in WG_ARMS]
    keep += ['k%d_%s_%s' % (k, p, m) for k in stages for p in ('q', 'rbf', 'lin', 'bestpooled') for m in ('acc', 'bacc', 'f1', 'auc')]
    P = {(r['model'], r['variant'], int(r['q']), int(r['seed'])): r for r in read_rows(folder + '/per_seed.csv', keep)}
    keep = ['stage', 'seedset', 'model', 'variant', 'comparator', 'metric', 'n_seeds', 'delta_mean'] + STATS + (['q'] if per_q else [])
    T = {(int(r['stage']), r['seedset'], r['model'], r['variant'], int(r['q']) if per_q else None, r['comparator'], r['metric']): r for r in read_rows(folder + '/' + table, keep)}
    return P, T


def wg_comp(pair, r, k, name):
    def rbf(tag):
        return (num(r['k%d_%s_C' % (k, tag)]), r['k%d_%s_gamma' % (k, tag)])
    if name == T_RBF:
        return ('pca:svm_rbf',) + rbf('rbf'), ['k%d_rbf_C' % k, 'k%d_rbf_gamma' % k]
    if name == T_LIN:
        return ('lin_tuned', num(r['k%d_lin_C' % k])), ['k%d_lin_C' % k]
    pk = r['k%d_bestpooled_pick' % k]
    col = ['k%d_bestpooled_pick' % k]
    if pk == 'pca:svm_rbf':
        return ('pca:svm_rbf',) + rbf('rbf'), col + ['k%d_rbf_C' % k, 'k%d_rbf_gamma' % k]
    if pk == 'full:svm_rbf':
        return ('full:svm_rbf',) + rbf('full_rbf'), col + ['k%d_full_rbf_C' % k, 'k%d_full_rbf_gamma' % k]
    if pk == 'pca:logreg':
        return ('pca:logreg', num(r['k%d_pca_logreg_C' % k])), col + ['k%d_pca_logreg_C' % k]
    if pk == 'full:logreg':
        return ('full:logreg', num(r['k%d_full_logreg_C' % k])), col + ['k%d_full_logreg_C' % k]
    if pk in STORED_CAND:
        return (pk, 'stored fit of the original run'), col
    stop(pair, 'best pick "%s" unknown' % pk)


def h_wg(pair, PT, folder, word, stages, per_q):
    P, T = PT
    lab, var = label_map(pair)
    if lab != 'huang':
        stop(pair, 'only the huang label was rerun')
    qs, pooled = qs_of(pair)
    if pooled == per_q:
        stop(pair, 'cell "%s" is not at the level of the table of the reader' % pair['cell'])
    ks = []
    for t in (pair['protocol'], pair['protocol_of_the_earlier_row']):
        m = re.match(r'^' + word + r' stage (\d+), seeds ', t)
        if not m or int(m.group(1)) not in stages:
            stop(pair, 'protocol "%s" is not "%s stage <k>, seeds ..."' % (t, word))
        ks.append(int(m.group(1)))
    code, seeds = one_seed_set(pair)
    comps = (pair['comparator'], pair['comparator_of_the_earlier_row'])
    if pair['quantum_arm'] != Q_T or pair['quantum_arm_of_the_earlier_row'] != Q_T or any(c not in WG_COMP for c in comps) or pair['metric'] not in METRIC:
        stop(pair, 'arm, comparator or metric unknown to the reader')
    a, b = table_rows(pair, T, [(ks[i], code, pair['encoder'], var, qs[0] if per_q else None, WG_COMP[comps[i]], METRIC[pair['metric']]) for i in (0, 1)], 'n_seeds')
    tb = table_text(pair, float(a['delta_mean']), float(b['delta_mean']), a, b, STATS)
    units = []
    for s in seeds:
        for q in qs:
            r = P.get((pair['encoder'], var, q, s))
            if r is None:
                stop(pair, 'no row of per_seed.csv for q %d seed %d' % (q, s))
            if float(r['degenerate']) != 0:
                stop(pair, 'degenerate unit q %d seed %d' % (q, s))
            units.append((q, s, r))
    check_n(pair, len(seeds))
    cols = set('k%d_q_C' % k for k in ks)

    def id_q(r, side):
        return ('C', num(r['k%d_q_C' % ks[side]]))

    def id_c(r, side):
        i, c = wg_comp(pair, r, ks[side], comps[side])
        cols.update(c)
        return i
    if ks[0] != ks[1] and comps[0] == comps[1]:
        same = 'ladder stages %d and %d of one model: the pick did not move, one fit read at two stages' % (ks[0], ks[1])
        other = 'ladder stages %d and %d of one model: another pick in some seeds, equal means' % (ks[0], ks[1])
    elif ks[0] == ks[1]:
        same = 'two comparators at stage %d with the same picked fit' % ks[0]
        other = 'two comparators at stage %d: another fit in some seeds, equal means' % ks[0]
    else:
        same = 'two comparators at stages %d and %d with the same picked fit' % (ks[0], ks[1])
        other = 'two comparators at stages %d and %d: another fit in some seeds, equal means' % (ks[0], ks[1])
    mc = METRIC[pair['metric']]

    def score(r, side):
        k, pc = ks[side], WG_SCORE[comps[side]]
        return (float(r['k%d_q_%s' % (k, mc)]), float(r['k%d_%s_%s' % (k, pc, mc)]),
                [float(r['k%d_q_%s' % (k, m)]) for m in ALL_M], [float(r['k%d_%s_%s' % (k, pc, m)]) for m in ALL_M])
    out = from_units(units, id_q, id_c, pooled, same, other, '', [tb], score, ALL_M)
    out['stored_in'] = folder + '/per_seed.csv: ' + ', '.join(sorted(cols))
    return out


# ------------------------------------------------------------------------------------------------- G6-M29
# cmp_aggregate.py:118-120: mlp_retuned and hgb_retuned are the feature set with the higher CV accuracy and best_enlarged the
# first maximum over 15 candidates; pick_first_max copies the scores of the pick, so the same pick is the same fit.
# cmp_aggregate.py:154-166: every arm mean is over the same seeds and q.
CMP_FIX = {'perceptron on the PCA features, retuned on 96 points': (('mlp_rt', 'pca'), 'pca_mlp_retuned'),
           'perceptron on the full embedding, retuned on 96 points': (('mlp_rt', 'full'), 'full_mlp_retuned'),
           'gradient boosting on the PCA features, retuned on 72 points': (('hgb_rt', 'pca'), 'pca_hgb_retuned'),
           'gradient boosting on the full embedding, retuned on 72 points': (('hgb_rt', 'full'), 'full_hgb_retuned'),
           'RBF kernel ridge, tuned': (('krr_rbf',), 'krr_rbf'), T_RBF: (('stored', 'pca:svm_rbf'), 'rbf_tuned'), T_LIN: (('stored', 'lin_tuned'), 'lin_tuned'),
           'perceptron on the PCA features, tuned on the 6 points of the original run': (('stored', 'pca:mlp'), 'pca_mlp_stored'),
           'perceptron on the full embedding, tuned on the 6 points of the original run': (('stored', 'full:mlp'), 'full_mlp_stored'),
           'gradient boosting on the PCA features, tuned on the 8 points of the original run': (('stored', 'pca:hgb'), 'pca_hgb_stored'),
           'gradient boosting on the full embedding, tuned on the 8 points of the original run': (('stored', 'full:hgb'), 'full_hgb_stored')}
CMP_PICK = {'perceptron, retuned on 96 points': ('mlp_retuned_pick', 'mlp_retuned'), 'gradient boosting, retuned on 72 points': ('hgb_retuned_pick', 'hgb_retuned'),
            B15: ('best_enlarged_pick', 'best_enlarged'), B10: ('k5_bestpooled_pick', 'best_stored')}
CMP_CAND = {'pca:mlp_retuned': ('mlp_rt', 'pca'), 'full:mlp_retuned': ('mlp_rt', 'full'), 'pca:hgb_retuned': ('hgb_rt', 'pca'),
            'full:hgb_retuned': ('hgb_rt', 'full'), 'pca:krr_rbf': ('krr_rbf',)}
CMP_QARM = {Q_T: 'q_svm', Q_KRR: 'q_krr'}


def load_cmp():
    keep = ['model', 'q', 'seed', 'mlp_retuned_pick', 'hgb_retuned_pick', 'best_enlarged_pick', 'k5_bestpooled_pick']
    P = {(r['model'], int(r['q']), int(r['seed'])): r for r in read_rows(CMP + '/per_seed.csv', keep)}
    T = {(r['seedset'], r['model'], r['arm']): r for r in read_rows(CMP + '/arm_means.csv', ['seedset', 'model', 'arm', 'n_seeds', 'test_acc_mean'])}
    return P, T


def h_cmp(pair, PT):
    P, T = PT
    if label_map(pair) != ('huang', 'bsp_r2') or pair['metric'] != 'accuracy':
        stop(pair, 'the comparators run holds the map bsp_r2, the label huang and test accuracy only')
    qs, pooled = qs_of(pair)
    if not pooled:
        stop(pair, 'arm_means.csv is pooled over q')
    for t in (pair['protocol'], pair['protocol_of_the_earlier_row']):
        if not re.match(r'^comparators run, seeds ', t):
            stop(pair, 'protocol "%s" is not of the comparators run' % t)
    code, seeds = one_seed_set(pair)
    comps, quants = (pair['comparator'], pair['comparator_of_the_earlier_row']), (pair['quantum_arm'], pair['quantum_arm_of_the_earlier_row'])
    if any(c not in CMP_FIX and c not in CMP_PICK for c in comps) or any(a not in CMP_QARM for a in quants):
        stop(pair, 'arm or comparator unknown to the reader')
    d = []
    for i in (0, 1):
        carm = CMP_FIX[comps[i]][1] if comps[i] in CMP_FIX else CMP_PICK[comps[i]][1]
        qr, cr = table_rows(pair, T, [(code, pair['encoder'], CMP_QARM[quants[i]]), (code, pair['encoder'], carm)], 'n_seeds')
        d.append(float(qr['test_acc_mean']) - float(cr['test_acc_mean']))
    tb = table_text(pair, d[0], d[1])
    units = []
    for s in seeds:
        for q in qs:
            r = P.get((pair['encoder'], q, s))
            if r is None:
                stop(pair, 'no row of per_seed.csv for q %d seed %d' % (q, s))
            units.append((q, s, r))
    check_n(pair, len(seeds))

    def id_c(r, side):
        c = comps[side]
        if c in CMP_FIX:
            return CMP_FIX[c][0]
        v = r[CMP_PICK[c][0]]
        if not v:
            stop(pair, 'column %s is empty' % CMP_PICK[c][0])
        if c == 'perceptron, retuned on 96 points':
            return ('mlp_rt', v)
        if c == 'gradient boosting, retuned on 72 points':
            return ('hgb_rt', v)
        return CMP_CAND.get(v, ('stored', v))
    cols = sorted(set(CMP_PICK[c][0] for c in comps if c in CMP_PICK))
    if not cols:
        return no_pick('two different models, equal numbers' if comps[0] != comps[1] else 'two quantum arms against one comparator',
                       CMP + '/per_seed.csv', 'neither comparator is a pick among candidates; the two rows are separate fits by their names; ' + tb)
    return from_units(units, lambda r, side: quants[side], id_c, pooled,
                      'one model under two names: the pick of the candidates is the named model in every fit',
                      'a pick among candidates and a named model: the pick is another model in some fits, equal means',
                      CMP + '/per_seed.csv: ' + ', '.join(cols), [tb])


# ------------------------------------------------------------------------------------------------- G6-10, G6-M30 to G6-M33
# qcp_aggregate.py:133-135: s<k>_mlp is the feature set with the higher CV accuracy, s<k>_best the first maximum over 15
# candidates, scores copied from the pick; the quantum side is the stored column q_svm_acc in every row (152-158).
# The stage "comparators run (stored)" holds the fits of the comparators run; stage 0 is the same 96-point grid fitted
# again in the ladder run (qcp_run.py:149-195), so a stored row and a stage 0 row are two runs even with one pick.
def load_mlp(means):
    keep = ['model', 'q', 'seed', 'mlp_retuned_pick', 'best_enlarged_pick', 'pca_mlp_rt_hp', 'full_mlp_rt_hp', 's0_pca_s0_same_pick_as_stored',
            'q_svm_acc', 'mlp_retuned_acc', 'best_enlarged_acc']
    for k in range(4):
        keep += ['s%d_mlp_pick' % k, 's%d_best_pick' % k, 's%d_mlp_acc' % k, 's%d_best_acc' % k, 's%d_pca_acc' % k, 's%d_full_acc' % k]
        for fs in ('pca', 'full'):
            keep += ['s%d_%s_%s' % (k, fs, x) for x in ('alpha', 'net', 'lr', 'pat')]
    P = {(r['model'], int(r['q']), int(r['seed'])): r for r in read_rows(MLP + '/per_seed.csv', keep)}
    if means:
        T = {(r['seedset'], r['model'], r['stage'], r['arm']): r for r in read_rows(MLP + '/stage_means.csv', ['seedset', 'model', 'stage', 'arm', 'n_seeds', 'test_acc_mean'])}
    else:
        T = {(r['stage'], r['seedset'], r['model'], r['comparator']): r
             for r in read_rows(MLP + '/contrasts.csv', ['stage', 'seedset', 'model', 'comparator', 'n_seeds', 'delta_mean'] + STATS)}
    return P, T


def mlp_hp_stored(pair, text):
    d = dict(x.split('=', 1) for x in text.split(';') if '=' in x)
    try:
        net = '-'.join(str(int(v)) for v in re.findall(r'\d+', d['hidden_layer_sizes']))
        return (num(d['alpha']), net, num(d['learning_rate_init']), num(d['n_iter_no_change']))
    except KeyError:
        stop(pair, 'stored perceptron pick "%s" cannot be read' % text)


def mlp_kind(pair, name, s):
    """Arm of the tables (mlp, pca_mlp, full_mlp, best_classical) for a comparator name of the readers at stage s ('cmp' or 0 to 3)."""
    if s == 'cmp':
        k = {'perceptron, retuned on 96 points': 'mlp', B15: 'best_classical'}.get(name)
    else:
        k = None
        for pat, kind, st in ((r'^perceptron, retuned on the ladder grid of stage (\d)$', 'mlp', s),
                              (r'^perceptron on the PCA features, retuned on the ladder grid of stage (\d)$', 'pca_mlp', s),
                              (r'^perceptron on the full embedding, retuned on the ladder grid of stage (\d)$', 'full_mlp', min(s, 1)),
                              (r'^best classical model \(15 candidates, perceptron of ladder stage (\d), CV pick\)$', 'best_classical', s)):
            m = re.match(pat, name)
            if m and int(m.group(1)) == st:
                k = kind
    if k is None:
        stop(pair, 'comparator "%s" does not belong to stage %s of the ladder' % (name, s))
    return k


def h_mlp(pair, PT, means):
    P, T = PT
    if label_map(pair) != ('huang', 'bsp_r2') or pair['metric'] != 'accuracy':
        stop(pair, 'the perceptron ladder holds the map bsp_r2, the label huang and test accuracy only')
    qs, pooled = qs_of(pair)
    if not pooled:
        stop(pair, 'the tables of the ladder are pooled over q')
    st = []
    for t in (pair['protocol'], pair['protocol_of_the_earlier_row']):
        m = re.match(r'^perceptron ladder stage (\d), seeds ', t)
        if m and int(m.group(1)) <= 3:
            st.append(int(m.group(1)))
        elif re.match(r'^perceptron ladder, stored rows of the comparators run, seeds ', t):
            st.append('cmp')
        else:
            stop(pair, 'protocol "%s" is not a stage of the perceptron ladder' % t)
    code, seeds = one_seed_set(pair)
    if pair['quantum_arm'] != Q_T or pair['quantum_arm_of_the_earlier_row'] != Q_T:
        stop(pair, 'quantum arm unknown to the reader')
    comps = (pair['comparator'], pair['comparator_of_the_earlier_row'])
    kinds = [mlp_kind(pair, comps[i], st[i]) for i in (0, 1)]
    label = lambda s: 'comparators run (stored)' if s == 'cmp' else 'stage %d' % s          # noqa: E731
    if means:
        if 'cmp' in st:
            stop(pair, 'the means readers do not read the stored stage')
        d = []
        for i in (0, 1):
            qr, cr = table_rows(pair, T, [(code, pair['encoder'], 'stored', 'q_svm'), (code, pair['encoder'], label(st[i]), kinds[i])], 'n_seeds')
            d.append(float(qr['test_acc_mean']) - float(cr['test_acc_mean']))
        tb = table_text(pair, d[0], d[1])
    else:
        if any(k not in ('mlp', 'best_classical') for k in kinds):
            stop(pair, 'contrasts.csv holds the comparators mlp and best_classical only')
        a, b = table_rows(pair, T, [(label(st[i]), code, pair['encoder'], kinds[i]) for i in (0, 1)], 'n_seeds')
        tb = table_text(pair, float(a['delta_mean']), float(b['delta_mean']), a, b, STATS)
    cols = set()

    def ladder(r, k, fs):
        kk = min(k, 1) if fs == 'full' else k            # the full embedding stopped at stage 1 and keeps its stage 1 pick
        cols.update('s%d_%s_%s' % (kk, fs, x) for x in ('alpha', 'net', 'lr', 'pat'))
        return ('perceptron', fs, num(r['s%d_%s_alpha' % (kk, fs)]), r['s%d_%s_net' % (kk, fs)], num(r['s%d_%s_lr' % (kk, fs)]), num(r['s%d_%s_pat' % (kk, fs)]))

    def stored(r, fs):
        cols.add('%s_mlp_rt_hp' % fs)
        return ('perceptron', fs) + mlp_hp_stored(pair, r['%s_mlp_rt_hp' % fs])

    def id_c(r, side):
        kind, s = kinds[side], st[side]
        if s == 'cmp':
            if kind == 'mlp':
                cols.add('mlp_retuned_pick')
                return stored(r, r['mlp_retuned_pick'])
            cols.add('best_enlarged_pick')
            v = r['best_enlarged_pick']
            return stored(r, v.split(':')[0]) if v.endswith(':mlp_retuned') else ('candidate', v)
        if kind == 'mlp':
            cols.add('s%d_mlp_pick' % s)
            return ladder(r, s, r['s%d_mlp_pick' % s])
        if kind in ('pca_mlp', 'full_mlp'):
            return ladder(r, s, kind.split('_')[0])
        cols.add('s%d_best_pick' % s)
        v = r['s%d_best_pick' % s]
        return ladder(r, s, v.split(':')[0]) if v.endswith(':mlp_widened') else ('candidate', v)
    units = []
    for s in seeds:
        for q in qs:
            r = P.get((pair['encoder'], q, s))
            if r is None:
                stop(pair, 'no row of per_seed.csv for q %d seed %d' % (q, s))
            units.append((q, s, r))
    check_n(pair, len(seeds))
    two_runs = ('cmp' in st) and st[0] != st[1]
    if two_runs:
        same = 'one grid of 96 points fitted in two runs (stored fits of the comparators run, refit of the ladder run) with the same pick: two fits'
        other = 'one grid of 96 points fitted in two runs (stored fits of the comparators run, refit of the ladder run): another pick in some seeds, equal means'
    elif st[0] == st[1]:
        same = 'one model under two names: the pick of the two feature sets is the named model in every fit'
        other = 'a pick of two feature sets and a named model: the pick is another model in some fits, equal means'
    else:
        same = 'ladder stages %s and %s: the pick did not move, one fit read at two stages' % (st[0], st[1])
        other = 'ladder stages %s and %s: another pick in some seeds, equal means' % (st[0], st[1])
    extra = [tb]
    if two_runs and 0 in st:
        flags = [r['s0_pca_s0_same_pick_as_stored'] for _, _, r in units]
        extra.append('the two rows come from two runs, so even an equal pick is a refit; the column s0_pca_s0_same_pick_as_stored written by the run is 1 in %d of %d fits'
                     % (sum(1 for f in flags if f not in ('', 'nan') and float(f) == 1), len(flags)))
    def score(r, side):
        kind, s = kinds[side], st[side]
        if s == 'cmp':
            col = 'mlp_retuned_acc' if kind == 'mlp' else 'best_enlarged_acc'
        else:
            col = 's%d_%s_acc' % (s, {'mlp': 'mlp', 'pca_mlp': 'pca', 'full_mlp': 'full', 'best_classical': 'best'}[kind])
        return float(r['q_svm_acc']), float(r[col]), [float(r['q_svm_acc'])], [float(r[col])]
    out = from_units(units, lambda r, side: 'stored quantum SVM (one column)', id_c, pooled, same, other, '', extra, score, ['acc'])
    out['stored_in'] = MLP + '/per_seed.csv: ' + ', '.join(sorted(cols))
    return out


# ------------------------------------------------------------------------------------------------- scale v3, wider grids
# aggregate_wide.py:549 one row per grid point; 86-90 the pick per fit; 115-139 the picks per stage, 137-138 a family that
# stopped keeps the picks of its last stage; 579-584 stage 9 = every ladder value; 60 readings A, B, C; 631-635 the
# quantum side of contrast C2w is the stored-design column q_cv_rule of the same run at every stage.
SC_FAM = {'svm_rbf_cv': 'RBFCV', 'svm_rbf_cv_widebw': 'RBFW'}
SC_CON = {('qsvm_cv_rule', 'svm_rbf_cv'): 'C2w', ('qsvm_sel', 'svm_rbf_cv_widebw'): 'S3w'}
SC_READ = {'A': list(range(10)), 'B': list(range(10, 20)), 'C': list(range(20))}
SC_STATS = ['sd_diff', 'ci90_lo', 'ci90_hi', 'p_ttest', 'p_signflip', 'n_seeds_quantum_lower']


def load_scale():
    P, V = {}, {}
    for r in read_rows(SCALE + '/picks_by_stage.csv', ['family', 'model', 'stage', 'q_label', 'seed', 'bw_name', 'bw_value', 'C', 'test_f1', 'test_auc']):
        k = (r['family'], r['model'], int(r['stage']), r['q_label'], int(r['seed']))
        P[k] = (r['bw_name'], num(r['bw_value']), num(r['C']))
        V[k] = {'f1': float(r['test_f1']), 'auc': float(r['test_auc'])}
    K = {(r['family'], r['model']): int(r['final_stage']) for r in read_rows(SCALE + '/wide_rule.csv', ['family', 'model', 'final_stage'])}
    T = {(r['contrast'], r['metric'], r['reading'], int(r['stage']), r['model'], r['q_label']): r
         for r in read_rows(SCALE + '/paired_tests_wide.csv', ['contrast', 'metric', 'reading', 'stage', 'model', 'q_label', 'n_seeds', 'mean_diff'] + SC_STATS)}
    return P, K, T, V


def h_scale(pair, PKT):
    P, K, T, V = PKT
    m = re.match(r'^q(\d+|full)$', pair['cell'])
    if pair['data_or_label'] != 'insurance' or not m or pair['metric'] not in ('f1', 'auc'):
        stop(pair, 'label, cell or metric unknown to the reader')
    ql = m.group(1)
    rd, ks = [], []
    for t in (pair['protocol'], pair['protocol_of_the_earlier_row']):
        mm = re.match(r'^reading ([ABC])/stage (\d)$', t)
        if not mm or int(mm.group(2)) not in (0, 1, 2, 3, 9):
            stop(pair, 'protocol "%s" is not "reading <A, B or C>/stage <k>"' % t)
        rd.append(mm.group(1))
        ks.append(int(mm.group(2)))
    if rd[0] != rd[1]:
        stop(pair, 'the two protocols name two readings (seed sets)')
    arms, comps = (pair['quantum_arm'], pair['quantum_arm_of_the_earlier_row']), (pair['comparator'], pair['comparator_of_the_earlier_row'])
    if any((a, c) not in SC_CON for a, c in zip(arms, comps)):
        stop(pair, 'contrast unknown to the reader')
    model = pair['encoder']
    a, b = table_rows(pair, T, [(SC_CON[(arms[i], comps[i])], pair['metric'], rd[i], ks[i], model, ql) for i in (0, 1)], 'n_seeds')
    tb = table_text(pair, float(a['mean_diff']), float(b['mean_diff']), a, b, SC_STATS)
    dq, dc, det, n = set(), set(), [], 0
    eq = [0, 0, 0, 0]
    for s in SC_READ[rd[0]]:
        keys = [(SC_FAM[comps[i]], model, ks[i], ql, s) for i in (0, 1)] + [('Q', model, ks[i], ql, s) for i in (0, 1) if arms[i] == 'qsvm_sel']
        if any(k not in P for k in keys):
            stop(pair, 'no pick in picks_by_stage.csv for seed %d' % s)
        n += 1
        fixed = 'q_cv_rule of the stored design (one fit at every stage)'
        q0 = fixed if arms[0] == 'qsvm_cv_rule' else P[('Q', model, ks[0], ql, s)]
        q1 = fixed if arms[1] == 'qsvm_cv_rule' else P[('Q', model, ks[1], ql, s)]
        c0, c1 = (comps[0],) + P[(SC_FAM[comps[0]], model, ks[0], ql, s)], (comps[1],) + P[(SC_FAM[comps[1]], model, ks[1], ql, s)]
        mt = pair['metric']
        v0, v1 = V[(SC_FAM[comps[0]], model, ks[0], ql, s)], V[(SC_FAM[comps[1]], model, ks[1], ql, s)]
        eq[1] += abs(v0[mt] - v1[mt]) <= 1e-12
        eq[3] += all(abs(v0[x] - v1[x]) <= 1e-12 for x in ('f1', 'auc'))
        if arms[0] == arms[1] == 'qsvm_cv_rule':                      # one stored-design column at every stage
            eq[0] += 1
            eq[2] += 1
        elif arms[0] == arms[1] == 'qsvm_sel':
            w0, w1 = V[('Q', model, ks[0], ql, s)], V[('Q', model, ks[1], ql, s)]
            eq[0] += abs(w0[mt] - w1[mt]) <= 1e-12
            eq[2] += all(abs(w0[x] - w1[x]) <= 1e-12 for x in ('f1', 'auc'))
        parts = []
        if q0 != q1:
            dq.add(s)
            parts.append('quantum %s / %s' % (show(q0), show(q1)))
        if c0 != c1:
            dc.add(s)
            parts.append('classical %s / %s' % (show(c0[1:]), show(c1[1:])))
        if parts:
            det.append('seed %d: ' % s + ', '.join(parts))
    check_n(pair, n)
    seeds = sorted(dq | dc)
    same = not seeds
    fams = sorted(set(SC_FAM[c] for c in comps) | ({'Q'} if 'qsvm_sel' in arms else set()))
    carried = 9 not in ks and all(min(ks) >= K[(f, model)] for f in fams)
    if arms[0] != arms[1]:
        what = 'two contrasts of the table'
    elif same and carried:
        what = 'stages %d and %d after the family stopped: the script carries the picks forward, one fit read at two stages' % (ks[0], ks[1])
    elif same:
        what = 'ladder stages %d and %d of one model: the pick did not move, one fit read at two stages' % (ks[0], ks[1])
    else:
        what = 'ladder stages %d and %d of one model: another pick in some seeds, equal means' % (ks[0], ks[1])
    if 9 in ks:
        what += ' (label 9 = every ladder value, added after the results were seen)'
    note = '%d fits compared (%d seeds); pick = bandwidth name, bandwidth value, C' % (n, n)
    if det:
        note += '; another pick (row / earlier row) in ' + '; '.join(det[:6]) + ('; and %d more seeds' % (len(det) - 6) if len(det) > 6 else '')
    note += '; ' + score_text(eq, n, ['f1', 'auc']) + '; ' + tb
    if 'qsvm_cv_rule' in arms:
        note += '; quantum side: the column q_cv_rule of the stored design of the same run at every stage (aggregate_wide.py:631-635), its own C is in no tracked table'
    note += '; final stage of the rule: ' + ', '.join('%s %d' % (f, K[(f, model)]) for f in fams)
    return {'picks_stored': 'yes', 'same_picks_in_every_seed': 'yes' if same else 'no', 'seeds_with_another_pick': ' '.join(str(s) for s in seeds),
            'side_that_differs': '' if same else 'both' if dq and dc else 'quantum' if dq else 'classical', 'what_the_pair_is': what,
            'stored_in': SCALE + '/picks_by_stage.csv: family (' + ', '.join(fams) + '), stage, seed, bw_name, bw_value, C; ' + SCALE + '/wide_rule.csv: final_stage',
            'note': note}


# ------------------------------------------------------------------------------------------------- G7-M01, G7-M03
# run_t07d.py:249-306: one cross-validation over the wider grid; the pick "w" over the wider grid and the pick "n" over
# the T07 grid; the Gram matrices are computed once per picked scale and the classifier is fitted once per arm.
# aggregate_t07d.py:51-55 and 174-179: means over seeds 0 to 9 of the rows of parts_stageA (stage B repeats them, 274-280).
T07_PROTO = {'T07d stage A, 200 iterations, wider grid, seeds 0 to 9': 'w', 'T07d stage A, 200 iterations, T07 grid computed again, seeds 0 to 9': 'n'}


def load_t07(table):
    T = {(r['method'], r['model'], int(r['q'])): r for r in read_rows(T07 + '/' + table, ['method', 'model', 'q', 'runs', 'mean_auc'])}
    return {}, T


def h_t07(pair, CT):
    cache, T = CT
    qs, pooled = qs_of(pair)
    if pair['data_or_label'] != 'insurance' or pooled or pair['metric'] != 'auc':
        stop(pair, 'label, cell or metric unknown to the reader')
    arms, comps = (pair['quantum_arm'], pair['quantum_arm_of_the_earlier_row']), (pair['comparator'], pair['comparator_of_the_earlier_row'])
    for t, a in zip((pair['protocol'], pair['protocol_of_the_earlier_row']), arms):
        if t not in T07_PROTO or not re.match(r'^(fid|pqk)(T200|U)[wn]$', a) or a[-1] != T07_PROTO[t]:
            stop(pair, 'protocol "%s" with arm "%s" is not a stage A arm' % (t, a))
    if comps != ('rbf_cv', 'rbf_cv'):
        stop(pair, 'comparator is not rbf_cv on both rows')
    d = []
    for i in (0, 1):
        qr, cr = table_rows(pair, T, [(arms[i], pair['encoder'], qs[0]), ('rbf_cv', pair['encoder'], qs[0])], 'runs')
        d.append(float(qr['mean_auc']) - float(cr['mean_auc']))
    tb = table_text(pair, d[0], d[1])
    if arms[0][:-1] != arms[1][:-1]:
        return no_pick('two different quantum models (%s, %s), equal numbers' % arms, T07 + '/parts_stageA', 'the two arms are not one kernel on two grids; ' + tb)
    units = []
    for s in range(10):
        key = (pair['encoder'], qs[0], s)
        if key not in cache:
            rel = '%s/parts_stageA/res_%s_q%d_insurance_none_n0_d0_s%d.csv' % (T07, pair['encoder'], qs[0], s)
            dd = {}
            for r in read_rows(rel, ['method', 'detail']):
                if r['detail']:
                    j = json.loads(r['detail'])
                    dd[r['method']] = (('scale', num(j['c'])),) + ((('mult', num(j['mult'])),) if 'mult' in j else ())
            cache[key] = dd
        if arms[0] not in cache[key] or arms[1] not in cache[key]:
            stop(pair, 'no row of the part file for seed %d' % s)
        units.append((qs[0], s, cache[key]))
    check_n(pair, len(units))
    return from_units(units, lambda dd, side: dd[arms[side]], lambda dd, side: 'rbf_cv (one stored column)', False,
                      'wider grid and T07 grid of one kernel: the same picked grid point in every seed, the same kernel matrices',
                      'wider grid and T07 grid of one kernel: another picked grid point in some seeds, equal means',
                      T07 + '/parts_stageA/res_<encoder>_q<q>_insurance_none_n0_d0_s<seed>.csv: method, detail (c, mult)',
                      [tb, 'the classifier is fitted once per arm on the kernel of the picked point (run_t07d.py:275-280, 298-305)'])


# ------------------------------------------------------------------------------------------------- G2-24
# aggregate_h2.py:191-229: pqk_cv_stored is the stored run (parts_b), pqk_cv_again the same search computed again and
# pqk_cv_ext the search on the extended grid (parts_ext); the picks are in the column detail of these part files, which
# are not tracked.  e1_summary.md gives only the number of runs with an identical pick over all cells.
E1_PROTO = {'E1 extended angle-scale grid': 'pqk_cv_ext', 'E1 rerun on the stored grid': 'pqk_cv_again', 'E1 stored value': 'pqk_cv_stored'}
E1_STATS = ['lo90', 'hi90', 'wins', 'p']


def load_e1():
    return {(r['regime'], r['a'], r['b'], r['model']): r for r in read_rows(E1 + '/e1_contrasts.csv', ['regime', 'a', 'b', 'model', 'n_seeds', 'mean_delta'] + E1_STATS)}


def h_e1(pair, T):
    m = re.match(r'^regime=(.+)$', pair['cell'])
    if (not m or pair['comparator'] != 'rbf_cv' or pair['comparator_of_the_earlier_row'] != 'rbf_cv' or pair['quantum_arm'] != 'pqk_cv'
            or pair['quantum_arm_of_the_earlier_row'] != 'pqk_cv' or pair['data_or_label'] != 'insurance' or pair['metric'] != 'auc'):
        stop(pair, 'cell, arm, comparator, label or metric unknown to the reader')
    protos = (pair['protocol'], pair['protocol_of_the_earlier_row'])
    if any(t not in E1_PROTO for t in protos):
        stop(pair, 'protocol unknown to the reader')
    a, b = table_rows(pair, T, [(m.group(1), E1_PROTO[t], 'rbf_cv', pair['encoder']) for t in protos], 'n_seeds')
    tb = table_text(pair, float(a['mean_delta']), float(b['mean_delta']), a, b, E1_STATS)
    kinds = sorted(E1_PROTO[t] for t in protos)
    what = ('one search run twice (stored run and the same grid computed again): two fits per seed' if kinds == ['pqk_cv_again', 'pqk_cv_stored']
            else 'the search on the extended grid and on the stored grid: two fits per seed')
    return no_pick(what, 'not tracked: column detail of the part files parts_b and parts_ext (aggregate_h2.py:191-199)',
                   'the pick (angle scale, gamma multiplier) of each run is not in a tracked table; e1_summary.md gives only a total over all cells; ' + tb
                   + '; by the numeric rule alone the pair would be a repeat')


# ------------------------------------------------------------------------------------------------- G2-M18 to G2-M21
# nv_merge.py:74-75: their_kernel = SVC(precomputed, C = 1) on the kernel of the authors' code, mps_kernel = the same
# classifier on the exact MPS kernel; max_abs_diff_to_mps is the largest element-wise difference of the two kernels.
NV_COMP = {'linear_unbal': 'linear', 'rbf_unbal': 'rbf', 'logreg_unbal': 'logreg', 'rbf_cv': 'rbf_cv'}
NV_VALUE = {'G2-M18': 'acc', 'G2-M19': 'acc_first5', 'G2-M20': 'acc', 'G2-M21': 'acc_first5'}


def h_nv(pair, cache):
    rel = pair['source_file']
    if rel not in cache:
        cache.clear()
        cache[rel] = {(int(r['q']), int(r['d']), r['method']): r for r in read_rows(rel, ['q', 'd', 'method', 'acc', 'acc_first5', 'max_abs_diff_to_mps'])}
    T = cache[rel]
    m = re.match(r'^N(\d+) q(\d+)$', pair['cell'])
    if not m or pair['data_or_label'] != 'mnist_7v9' or pair['metric'] != 'accuracy' or pair['quantum_arm'] != 'qsvm_b1' or pair['quantum_arm_of_the_earlier_row'] != 'qsvm_b1':
        stop(pair, 'cell, label, metric or arm unknown to the reader')
    d, q = int(m.group(1)), int(m.group(2))
    five = NV_VALUE[pair['reader']] == 'acc_first5'
    meth = []
    for t in (pair['protocol'], pair['protocol_of_the_earlier_row']):
        if t.endswith('/first 5 validation rows') != five:
            stop(pair, 'protocol "%s" is not of the score column of the reader' % t)
        if "kernel from the authors' code" in t:
            meth.append('their_kernel')
        elif 'exact MPS kernel' in t:
            meth.append('mps_kernel')
        else:
            stop(pair, 'protocol "%s" names neither kernel code' % t)
    comps = [NV_COMP.get(c) for c in (pair['comparator'], pair['comparator_of_the_earlier_row'])]
    if None in comps:
        stop(pair, 'comparator unknown to the reader')
    check_n(pair, 1, 'split per row')
    v = NV_VALUE[pair['reader']]
    dd = []
    for i in (0, 1):
        qr, cr = table_rows(pair, T, [(q, d, meth[i]), (q, d, comps[i])])
        dd.append(float(qr[v]) - float(cr[v]))
    tb = table_text(pair, dd[0], dd[1])
    if meth[0] == meth[1]:
        return no_pick('two different classical models, equal numbers' if comps[0] != comps[1] else 'one row twice', rel, 'one split; ' + tb)
    x = T[(q, d, 'their_kernel')]['max_abs_diff_to_mps']
    zero = x not in ('', 'nan') and float(x) == 0.0
    return no_pick('one classifier (SVC on a precomputed kernel, C = 1) on one kernel computed by two codes: two fit calls' + ('' if comps[0] == comps[1] else ', and two classical models'),
                   rel + ': max_abs_diff_to_mps',
                   'nothing is picked on the quantum side (C fixed at 1, nv_merge.py:74-75) and there is one split, so no pick can be compared; '
                   + ('the two kernel matrices are equal element by element (max_abs_diff_to_mps = 0 in the row of their_kernel)' if zero else 'max_abs_diff_to_mps is not 0: the two kernel matrices differ')
                   + '; the classical side is one row of the table for both readings; ' + tb)


# ------------------------------------------------------------------------------------------------- G4-M39 to G4-M44, G4-M48 to G4-M51
# run_q2sar.py:82-83 and run_followup_design.py:115-116: svm_rbf = SVC(kernel rbf, gamma scale, C = 1) on the PCA features;
# q2sar_lib.py:129-131, 147-149, 203-206 with run_q2sar.py:42, 57-58 (run_followup_design.py:80, 87, 96-97): k_rbf_g1 (rbf_g1) =
# SVC(precomputed, C = 1) on the RBF kernel at gamma = 1 / (features x variance), the value sklearn calls scale.  One formula,
# two names, two fit calls.  Neither model has a pick.
FD_COMP = {'gb_default_unbal': 'gb', 'rf_default_unbal': 'rf', 'logreg_default_unbal': 'lr', 'svm_rbf_unbal': 'svm_rbf', 'k_rbf_g1_unbal': 'rbf_g1',
           'CMKL_avg_unbal': 'CMKL_avg', 'CMKL3_avg_unbal': 'CMKL3_avg', 'CMKL_cka_tuned': 'CMKL_cka', 'CMKL3_cka_tuned': 'CMKL3_cka',
           'CMKL_alignf_tuned': 'CMKL_alignf', 'CMKL3_alignf_tuned': 'CMKL3_alignf'}
FD_VALUE = {'G4-M39': 'auc_q4', 'G4-M40': 'auc_q4', 'G4-M41': 'auc_q4', 'G4-M42': 'auc_best_q_on_test', 'G4-M43': 'auc_best_q_on_test', 'G4-M44': 'auc_best_q_on_test'}
Q2_COMP = {'gb_default_unbal': 'gb', 'gb_cv': 'gb_cv', 'rf_default_unbal': 'rf', 'logreg_default_unbal': 'lr', 'svm_rbf_unbal': 'svm_rbf', 'svm_rbf_cv': 'svm_rbf_cv',
           'C_avg_unbal': 'C_avg', 'C_cka_tuned': 'C_cka', 'C_cvsel': 'C_cvsel', 'C_ckaw_tuned': 'C_ckaw', 'k_rbf_g0.25_unbal': 'k_rbf_g0.25',
           'k_rbf_g1_unbal': 'k_rbf_g1', 'k_rbf_g4_unbal': 'k_rbf_g4'}
RBF_TWINS = ({'svm_rbf', 'rbf_g1'}, {'svm_rbf', 'k_rbf_g1'})
Q2_LABEL = 'DYRK1A active (pIC50 >= 6), public ChEMBL'


def q2_what(meths, arms):
    if arms[0] != arms[1]:
        return 'two quantum models, equal numbers'
    if set(meths) in RBF_TWINS:
        return 'one RBF SVM formula (gamma scale, C = 1) under two names, fitted twice by two code paths (SVC on the features, SVC on the precomputed kernel): two fits'
    return 'two different classical models, equal numbers'


def load_fd(pairs):
    T = {(r['mode'], r['method']): r for r in read_rows(Q2 + '/fd_summary.csv', ['mode', 'method', 'auc_q4', 'auc_best_q_on_test'])}
    need = set(FD_COMP.get(p[c]) for p in pairs for c in ('comparator', 'comparator_of_the_earlier_row'))
    S = {}
    for r in read_rows(Q2 + '/fd_all_results.csv', ['mode', 'seed', 'q', 'method', 'auc']):
        if r['method'] in need:
            S[(r['mode'], int(r['seed']), int(r['q']), r['method'])] = float(r['auc'])
    return T, S


def h_fd(pair, TS):
    T, S = TS
    v = FD_VALUE[pair['reader']]
    best = v == 'auc_best_q_on_test'
    m = re.match(r'^q picked per split on the test score among 4 to 13 \((\S+)\)$' if best else r'^q4 (\S+)$', pair['cell'])
    if not m or pair['data_or_label'] != Q2_LABEL or pair['metric'] != 'auc' or pair['protocol'] != pair['protocol_of_the_earlier_row']:
        stop(pair, 'cell, label, metric or protocol unknown to the reader')
    mode = m.group(1)
    arms = (pair['quantum_arm'], pair['quantum_arm_of_the_earlier_row'])
    meths = tuple(FD_COMP.get(c) for c in (pair['comparator'], pair['comparator_of_the_earlier_row']))
    if None in meths:
        stop(pair, 'comparator unknown to the reader')
    d = []
    for i in (0, 1):
        qr, cr = table_rows(pair, T, [(mode, arms[i]), (mode, meths[i])])
        d.append(float(qr[v]) - float(cr[v]))
    tb = table_text(pair, d[0], d[1])
    val = {}
    for x in set(meths):
        per = {}
        for (mo, seed, q, me), auc in S.items():
            if mo == mode and me == x and (best or q == 4):
                per[seed] = max(per[seed], auc) if seed in per else auc
        val[x] = per
    seeds = sorted(set(val[meths[0]]) & set(val[meths[1]]))
    check_n(pair, len(seeds), 'splits in fd_all_results.csv')
    eq = sum(1 for s in seeds if abs(val[meths[0]][s] - val[meths[1]][s]) <= 1e-12)
    return no_pick(q2_what(meths, arms), Q2 + '/fd_all_results.csv: mode, seed, q, method, auc (per split; no pick column)',
                   'neither comparator has a pick (fixed hyperparameters); the per-split test AUC' + (' (largest over q 4 to 13)' if best else ' at q 4')
                   + ' of the two comparators is equal to 1e-12 in %d of %d splits; the quantum side is one row for both; ' % (eq, len(seeds)) + tb)


def load_q2(pairs):
    T = {(r['mode'], int(r['q']), r['leak'], r['angle'], int(r['n_split']), r['method']): r
         for r in read_rows(Q2 + '/q2sar_summary.csv', ['mode', 'q', 'leak', 'angle', 'n_split', 'method', 'auc'])}
    need = set(Q2_COMP.get(p[c]) for p in pairs for c in ('comparator', 'comparator_of_the_earlier_row'))
    S = {}
    for r in read_rows(Q2 + '/q2sar_all_results.csv', ['mode', 'q', 'seed', 'leak', 'angle', 'method', 'auc']):
        if r['method'] in need:
            S[(r['mode'], int(r['q']), r['leak'], r['angle'], int(r['seed']), r['method'])] = float(r['auc'])
    return T, S


def h_q2(pair, TS):
    T, S = TS
    m = re.match(r'^q(\d+) (\S+)$', pair['cell'])
    p = re.match(r'^(\d+) random stratified splits/angle=(\S+) leak=(\S+)$', pair['protocol'])
    if not m or not p or pair['protocol'] != pair['protocol_of_the_earlier_row'] or pair['data_or_label'] != Q2_LABEL or pair['metric'] != 'auc':
        stop(pair, 'cell, protocol, label or metric unknown to the reader')
    q, mode, n, angle, leak = int(m.group(1)), m.group(2), int(p.group(1)), p.group(2), p.group(3)
    arms = (pair['quantum_arm'], pair['quantum_arm_of_the_earlier_row'])
    meths = tuple(Q2_COMP.get(c) for c in (pair['comparator'], pair['comparator_of_the_earlier_row']))
    if None in meths:
        stop(pair, 'comparator unknown to the reader')
    d = []
    for i in (0, 1):
        qr, cr = table_rows(pair, T, [(mode, q, leak, angle, n, arms[i]), (mode, q, leak, angle, n, meths[i])])
        d.append(float(qr['auc']) - float(cr['auc']))
    tb = table_text(pair, d[0], d[1])
    val = {x: {seed: auc for (mo, qq, le, an, seed, me), auc in S.items() if (mo, qq, le, an, me) == (mode, q, leak, angle, x)} for x in set(meths)}
    seeds = sorted(set(val[meths[0]]) & set(val[meths[1]]))
    check_n(pair, len(seeds), 'splits in q2sar_all_results.csv')
    eq = sum(1 for s in seeds if abs(val[meths[0]][s] - val[meths[1]][s]) <= 1e-12)
    return no_pick(q2_what(meths, arms), Q2 + '/q2sar_all_results.csv: mode, q, leak, angle, seed, method, auc (per split; no pick for these two models)',
                   'neither comparator has a pick (fixed hyperparameters); the per-split test AUC of the two comparators is equal to 1e-12 in %d of %d splits; '
                   'the quantum side is one row for both; ' % (eq, len(seeds)) + tb)


# ------------------------------------------------------------------------------------------------- main
def main(tree, pairs_path, out_path):
    global TREE
    TREE = tree
    csv.field_size_limit(1 << 30)
    with open(pairs_path, newline='') as f:
        rd = csv.DictReader(f)
        if rd.fieldnames != PAIR_COLS:
            raise Unmapped('repeat_facts_B: PAIRS does not have the 18 expected columns: %s' % rd.fieldnames)
        mine = [(i, r) for i, r in enumerate(rd) if r['reader'] in SOURCE]
    facts = {}
    for name, readers in GROUPS:
        group = [(i, r) for i, r in mine if r['reader'] in readers]
        work = []
        for i, r in group:
            if r['source_file'] != SOURCE[r['reader']]:
                stop(r, 'source_file is not the table of the reader (%s)' % SOURCE[r['reader']])
            if r['same_seed_set'] == '1':
                work.append((i, r))
            else:
                facts[i] = {'picks_stored': '', 'same_picks_in_every_seed': '', 'seeds_with_another_pick': '', 'side_that_differs': '',
                            'what_the_pair_is': 'two seed sets (same_seed_set = 0): other fits by the rule, not examined', 'stored_in': '', 'note': ''}
        if not work:
            continue
        if name == 'fr':
            D = load_fr()
            fn = lambda r: h_fr(r, D)                                                              # noqa: E731
        elif name == 'wg_cells':
            D = load_wg(WG, range(5), 'cells.csv', True)
            fn = lambda r: h_wg(r, D, WG, 'widened grids', range(5), True)                         # noqa: E731
        elif name == 'wg_maps':
            D = load_wg(WG, range(5), 'map_level.csv', False)
            fn = lambda r: h_wg(r, D, WG, 'widened grids', range(5), False)                        # noqa: E731
        elif name == 'wg2':
            D = load_wg(WG2, range(7), 'map_level.csv', False)
            fn = lambda r: h_wg(r, D, WG2, 'second widening', range(7), False)                     # noqa: E731
        elif name == 'cmp':
            D = load_cmp()
            fn = lambda r: h_cmp(r, D)                                                             # noqa: E731
        elif name == 'mlp_contrasts':
            D = load_mlp(False)
            fn = lambda r: h_mlp(r, D, False)                                                      # noqa: E731
        elif name == 'mlp_means':
            D = load_mlp(True)
            fn = lambda r: h_mlp(r, D, True)                                                       # noqa: E731
        elif name == 'scale':
            D = load_scale()
            fn = lambda r: h_scale(r, D)                                                           # noqa: E731
        elif name == 't07_A':
            D = load_t07('t07d_A_means.csv')
            fn = lambda r: h_t07(r, D)                                                             # noqa: E731
        elif name == 't07_B':
            D = load_t07('t07d_B_means.csv')
            fn = lambda r: h_t07(r, D)                                                             # noqa: E731
        elif name == 'e1':
            D = load_e1()
            fn = lambda r: h_e1(r, D)                                                              # noqa: E731
        elif name == 'nv':
            D = {}
            fn = lambda r: h_nv(r, D)                                                              # noqa: E731
        elif name == 'fd':
            D = load_fd([r for _, r in work])
            fn = lambda r: h_fd(r, D)                                                              # noqa: E731
        else:
            D = load_q2([r for _, r in work])
            fn = lambda r: h_q2(r, D)                                                              # noqa: E731
        for i, r in work:
            facts[i] = fn(r)
        D = None
    with open(out_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=PAIR_COLS + FACT_COLS)
        w.writeheader()
        for i, r in mine:
            row = dict(r)
            row.update(facts[i])
            w.writerow(row)
    n = len(mine)
    yes = sum(1 for i, _ in mine if facts[i]['same_picks_in_every_seed'] == 'yes')
    no = sum(1 for i, _ in mine if facts[i]['same_picks_in_every_seed'] == 'no')
    nop = sum(1 for i, _ in mine if facts[i]['picks_stored'] == 'no')
    print('repeat_facts_B: %d pairs written; same picks in every seed %d; another pick %d; no pick stored %d; other seed set (not examined) %d'
          % (n, yes, no, nop, n - yes - no - nop))


if __name__ == '__main__':
    if len(sys.argv) != 4:
        sys.exit('usage: python3 -I repeat_facts_B.py TREE PAIRS OUT')
    try:
        main(sys.argv[1], sys.argv[2], sys.argv[3])
    except Unmapped as e:
        sys.exit(str(e))
