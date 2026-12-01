#!/usr/bin/env python3
"""selection_G2.py: which kernel the selecting and weighting arms of 2026-11_method_hybrid_kernels_pqk used.
Standard library only. Reads the tracked per-seed files of the mirror and writes selection_G2.csv (output 1),
selection_sources_G2.json (output 2) and selection_safe_G2.json (output 3) next to this script.
  python3 selection_G2.py [TREE]
Counts and mean weights only (fit-level facts); no scores."""
import collections, csv, glob, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(HERE), 'lca_tree')
F = '2026-11_method_hybrid_kernels_pqk'
D = os.path.join(TREE, 'results', F)
ENC = ['medsiglip-448-v2', 'rad-dino']
COLS = ['fit_set', 'label', 'encoder', 'q', 'size', 'arm', 'rule_kind', 'members_quantum_or_hybrid', 'members_classical', 'fits', 'fits_with_a_quantum_member', 'fits_classical_only', 'fits_not_stored',
        'mean_weight_of_the_quantum_members', 'picks', 'stored_in', 'note']
SEL, WGT, AVG = 'selects one kernel', 'weights the kernels', 'plain average'
RULE_KIND = {'avg': AVG, 'cka_select': SEL, 'cv_select': SEL, 'cka_weight': WGT, 'alignf': WGT, 'cvgrid': WGT, 'mkl': WGT}
# member sets (quantum or hybrid members, classical members), from the run scripts
SETS = {'H': (8, 3, 'quantum: 8 fidelity kernels (bsp_b1, bsp_b0.25, bsp_r2, bsp_r3, zz_r1_b0.5, zz_r2_b0.5, hwe_r2_b1, hwe_r2_b0.5); classical: rbf_g0.25, rbf_g1, rbf_g4 (run.py:35-36, 174)'),
        'H7s2': (4, 3, 'quantum: fid_b1, fid_rule, pqk_b1_med, pqk_rule_med; classical: rbf_g0.25, rbf_g1, rbf_g4 (run_scale.py)'),
        'HE': (6, 3, 'quantum: fid_zz2_rule, fid_hwe2_rule, fid_hwe3_rule, pqk_zz2_rule, pqk_hwe2_rule, pqk_hwe3_rule; classical: rbf_g0.25, rbf_g1, rbf_g4 (run_entangling.py:173)'),
        'HEx': (6, 3, 'quantum: fidexp_zz2_rule, fidexp_hwe2_rule, fidexp_hwe3_rule, pqk_zz2_rule, pqk_hwe2_rule, pqk_hwe3_rule; classical: rbf_g0.25, rbf_g1, rbf_g4 (run_entangling.py:174)'),
        'HB': (4, 3, 'quantum: fid_cv, fid_exp, pqk_cv, pqk_rule; classical: rbf_g0.25, rbf_g1, rbf_g4 (run_b.py:305)'),
        'H7': (4, 3, 'quantum: fid_b1, fid_rule, pqk_med, pqk_rule; classical: rbf_g0.25, rbf_g1, rbf_g4 (run_b.py:304)'),
        'HBgrid': (2, 1, 'group of three: quantum fid_cv, pqk_cv; classical rbf_g1 (run_b.py:315)')}


def rd(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def is_classical(member):
    return member.startswith(('rbf_', 'linear', 'poly', 'laplacian'))


def setkey(arm, stage2=False):
    s = arm.split('_')[0]
    if arm.endswith('cvgrid'):
        return 'HBgrid'
    return {'H': 'H', 'HE': 'HE', 'HEx': 'HEx', 'HB': 'HB', 'H7': 'H7s2' if stage2 else 'H7'}[s]


def rule_of(arm):
    return arm.split('_', 1)[1]


ROWS = []


def add(fit_set, label, enc, q, size, arm, fits, withq, classical, notstored, meanw, picks, stored_in, note, stage2=False):
    nq, nc, members = SETS[setkey(arm, stage2)]
    ROWS.append(dict(fit_set=fit_set, label=label, encoder=enc, q=q, size=size, arm=arm, rule_kind=RULE_KIND[rule_of(arm)], members_quantum_or_hybrid=nq, members_classical=nc, fits=fits,
                     fits_with_a_quantum_member=withq, fits_classical_only=classical, fits_not_stored=notstored, mean_weight_of_the_quantum_members=meanw, picks=picks, stored_in=stored_in,
                     note=(note + ' ' if note else '') + 'Members: ' + members))


def from_detail(rows, fit_set, stored_in, arms_prefix, seeds=None, stage2=False, note=''):
    """rows: per-seed result rows with model, q, seed, method, detail (JSON member -> weight)."""
    cells = collections.defaultdict(list)
    for r in rows:
        if r['method'].startswith(arms_prefix) and r.get('family') == 'set' and (seeds is None or int(r['seed']) in seeds):
            cells[(r['model'], int(r['q']), r['method'])].append(r)
    for (model, q, arm), rs in sorted(cells.items()):
        kind = RULE_KIND[rule_of(arm)]
        withq = cl = ns = 0
        wsum = []
        picks = collections.Counter()
        assert len({r['seed'] for r in rs}) == len(rs), (model, q, arm)
        for r in rs:
            if not r['detail']:
                ns += 1
                continue
            w = {k: float(v) for k, v in json.loads(r['detail']).items() if float(v) > 0}
            qw = sum(v for k, v in w.items() if not is_classical(k))
            if kind == SEL:
                assert len(w) == 1, (arm, w)
                picks[next(iter(w))] += 1
            else:
                wsum.append(qw / sum(w.values()))
            if qw > 0:
                withq += 1
            else:
                cl += 1
        add(fit_set, 'insurance', model, q, 'full', arm, len(rs), withq, cl, ns, '' if kind == SEL else '%.4f' % (sum(wsum) / len(wsum)),
            '; '.join('%s: %d' % kv for kv in sorted(picks.items(), key=lambda kv: (-kv[1], kv[0]))), stored_in, note, stage2)


def not_stored(fit_set, label, q_list, size, arms, fits, why, encoders=ENC):
    for enc in encoders:
        for q in q_list:
            for arm in arms:
                if rule_of(arm) == 'avg':
                    nq, nc, _ = SETS[setkey(arm)]
                    add(fit_set, label, enc, q, size, arm, fits, fits, 0, 0, '%.4f' % (nq / (nq + nc)), '', 'rule: uniform weights (run.py:114-115); number of fits from the census table',
                        'Plain average: every member has the same positive weight by the rule; nothing fit-specific to store.')
                else:
                    add(fit_set, label, enc, q, size, arm, fits, '', '', fits, '', '', 'not stored', why)


# ---------------------------------------------------------------- 1. entangling-circuit run (C4)
ent = rd(os.path.join(D, 'ent_all_results.csv'))
from_detail(ent, 'ent_all_results.csv (C4, seeds 0-19)', F + '/ent_all_results.csv, column detail', ('HE_', 'HEx_'))
# ---------------------------------------------------------------- 2. first study: stage 1 (parts) and stage 2 (parts_scale)
p1 = [r for f in sorted(glob.glob(os.path.join(D, 'parts', 'res_*.csv'))) for r in rd(f)]
p2 = [r for f in sorted(glob.glob(os.path.join(D, 'parts_scale', 'res_*.csv'))) for r in rd(f)]
for name, seeds in (('seeds 0-9', range(0, 10)), ('seeds 10-19', range(10, 20)), ('seeds 0-19', range(0, 20))):
    from_detail(p1, 'parts (stage 1), ' + name, F + '/parts/res_*.csv, column detail (all_results.csv holds seeds 0 to 9 of the same rows)', ('H_',), set(seeds))
    from_detail(p2, 'parts_scale (stage 2), ' + name, F + '/parts_scale/res_*.csv, column detail (scale_all_results.csv holds seeds 0 to 9 of the same rows)', ('H7_',), set(seeds), stage2=True)
# ---------------------------------------------------------------- 3. main table (parts_b, main label, full size): weights_per_seed.csv
W = rd(os.path.join(D, 'weights_per_seed.csv'))
MEM = ['fid_cv', 'fid_exp', 'pqk_cv', 'pqk_rule', 'rbf_g0.25', 'rbf_g1', 'rbf_g4']
MAIN = 'parts_b main label (weights_per_seed.csv)'
cells = collections.defaultdict(list)
for r in W:
    cells[(r['model'], int(r['q']), 'HB_' + r['rule'])].append(r)
QS = [4, 8, 12, 64, 128, 256]
for (model, q, arm), rs in sorted(cells.items()):
    kind = RULE_KIND[rule_of(arm)]
    withq = sum(float(r['quantum']) > 0 for r in rs)
    picks = collections.Counter()
    if kind == SEL:
        for r in rs:
            picks[max(MEM, key=lambda m: float(r[m]))] += 1
    add(MAIN, 'insurance', model, q, 'full', arm, len(rs), withq, len(rs) - withq, 0, '' if kind == SEL else '%.4f' % (sum(float(r['quantum']) for r in rs) / len(rs)),
        '; '.join('%s: %d' % kv for kv in sorted(picks.items(), key=lambda kv: (-kv[1], kv[0]))), F + '/weights_per_seed.csv (columns of the seven members, column quantum)',
        'From parts_b by aggregate_weights.py; for alignf the stored weights are rounded and members below 0.02 are not stored, then renormalised.' if kind == WGT else 'From parts_b by aggregate_weights.py (one-hot pick).')
NPB = 'The parts folder of these fits is not tracked (README: per-seed result folders stay on the cluster) and no tracked table holds the pick or the weights.'
not_stored('parts_b main label (not in weights_per_seed.csv)', 'insurance', QS, 'full', ['HB_avg', 'HB_cvgrid', 'H7_avg', 'H7_alignf', 'H7_cka_select', 'H7_cv_select'], 20,
           'aggregate_weights.py tabulates only HB_alignf, HB_cka_select and HB_cv_select; ' + NPB)
# ---------------------------------------------------------------- 4. fit sets whose parts are not tracked
HB3 = ['HB_alignf', 'HB_cka_select', 'HB_cv_select']
HB4 = ['HB_avg'] + HB3
H74 = ['H7_avg', 'H7_alignf', 'H7_cka_select', 'H7_cv_select']
for n in (100, 200, 283, 400, 600):
    not_stored('parts_b C2 (training subsample draw 0)', 'insurance', [4, 8], 'ntrain %d draw 0' % n, HB4 + H74, 20, NPB)
LABELS = sorted({r['label'] for r in rd(os.path.join(D, 'c3_contrasts.csv'))})
for lab in LABELS:
    not_stored('parts_b C3 (finding labels, q 4 to 12)', lab, [4, 8, 12], 'full', HB4 + H74, 20, NPB)
    not_stored('parts_b02 (finding labels, q 64 to 256)', lab, [64, 128, 256], 'full', HB3, 20, NPB)
for pl in ('fid', 'pqk', 'rbf'):
    for fl in ('0.0', '0.03', '0.1'):
        not_stored('parts_b C1 (planted labels, q 4 to 12)', 'insurance (planted=%s flip=%s)' % (pl, fl), [4, 8, 12], 'full', ['H7_cv_select', 'HB_cv_select'], 20, NPB)
for pl in ('pqk', 'rbf'):
    for fl in ('0.0', '0.1'):
        not_stored('parts_p1 (planted labels, q 64 to 256)', 'insurance (planted=%s flip=%s)' % (pl, fl), [64, 128, 256], 'full', ['HB_alignf', 'HB_cv_select'], 10, NPB)
not_stored('parts_neg (N1, labels permuted)', 'insurance, labels permuted', QS, 'full', HB4 + ['HB_cvgrid'] + H74, 20, NPB)
for ds in ('dyrk1a', 'fmnist_coat_pullover'):
    not_stored('parts_b01 (public data, also the HB side of B01b)', ds, [4, 8, 12, 64], 'full', HB4, 100, NPB, encoders=['none'])
    not_stored('parts_b01 (public data, also the HB side of B01b)', ds + ' (planted=pqk)', [8, 64], 'full', HB4, 100, NPB, encoders=['none'])
not_stored('parts_x03 (temporal split)', 'insurance', [8, 12, 64], 'full (temporal split)', HB3, 20, NPB)
not_stored('parts_m22b (MinMax fitted on training rows)', 'insurance', QS, 'full', HB3, 20, NPB)
not_stored('parts_d20_first (tie-break first)', 'insurance', QS, 'full', HB3, 20, NPB)
not_stored('parts_d20_last (tie-break last)', 'insurance', QS, 'full', HB3, 20, NPB)
not_stored('parts_scores (code-identical rerun: C13, D20b, S18)', 'insurance', QS, 'full', HB3, 20, NPB)
not_stored('parts_b33 (SVC tolerance 1e-6, seeds 0 to 4)', 'insurance', [8, 64], 'full', HB3, 5, NPB)
not_stored('parts_fixleak (L1, seeds 0 to 9)', 'insurance', [8, 64], 'full', ['HB_alignf'], 10, NPB)
not_stored('parts_k09 (K09)', 'insurance', [8, 12, 64, 256], 'full', ['HB_alignf'], 20, NPB)
not_stored('parts_l55 (L55 learned weights)', 'insurance', [4, 8, 12, 64], 'full', ['HB_mkl', 'H7_mkl'], 20, NPB + ' l55_summary.md gives one mean share over all runs, not per fit.')
for arm_ in ('pls', 'lda'):
    not_stored('parts_l56_%s (L56 first run)' % arm_, 'insurance', [4, 8, 12, 64, 128], 'full (%s projection)' % arm_, ['HB_alignf'], 20, NPB)
for fs, pr in (('parts_l56b_fair', 'nested PLS'), ('parts_l56b_null', 'PLS on permuted labels'), ('parts_l56c_rand', 'random projection'), ('parts_l56c_pca', 'nested PCA')):
    not_stored(fs + ' (L56b, L56c)', 'insurance', [4, 8, 12, 64, 128], 'full (%s)' % pr, ['HB_alignf'], 20, NPB)

with open(os.path.join(HERE, 'selection_G2.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=COLS)
    w.writeheader()
    w.writerows(ROWS)

# ---------------------------------------------------------------- output 2: which census tables each fit set feeds
P = F + '/'
SRC = []


def src(source_file, protocol_starts_with, fit_set, how, cell_to_q, cell_starts_with=''):
    d = dict(source_file=P + source_file, protocol_starts_with=protocol_starts_with, fit_set=fit_set, how=how, cell_to_q=cell_to_q)
    if cell_starts_with:
        d['cell_starts_with'] = cell_starts_with
    SRC.append(d)


REGQ = 'regime=q 4-12 pools q 4, 8, 12; regime=q 64-256 pools q 64, 128, 256; regime=q 4-256 pooled pools all six'
PERQ = 'q<n> is q n'
MNS = MAIN + ' for HB_alignf, HB_cka_select, HB_cv_select; parts_b main label (not in weights_per_seed.csv) for HB_avg, HB_cvgrid and the H7 arms'
src('b_contrasts.csv', '', MNS, 'aggregate_b.py:12, 91-110 builds the table from parts_b (insurance, no planting, full training size).', REGQ)
src('b_means.csv', 'follow-up B stored fits', MNS, 'aggregate_b.py:95-96 means per encoder, q and method over the same parts_b rows.', PERQ)
src('m22b_cells.csv', 'follow-up B stored fits', MNS, 'aggregate_r4.py:149, 340-350 column old = cell means of parts_b.', PERQ)
src('m22b_cells.csv', 'M22b full rerun', 'parts_m22b (MinMax fitted on training rows)', 'aggregate_r4.py:354-364 column new from parts_m22b.', PERQ)
src('d20_cells.csv', 'D20 tie-break first', 'parts_d20_first (tie-break first)', 'aggregate_r4.py:375-401 column new, arm first.', PERQ)
src('d20_cells.csv', 'D20 tie-break last', 'parts_d20_last (tie-break last)', 'aggregate_r4.py:375-401 column new, arm last.', PERQ)
for nm, tag, agg in (('c12_contrasts.csv', 'H1 control', 'aggregate_c12.py:50-52'), ('h2_contrasts.csv', 'H2 control', 'aggregate_h2.py:71-77')):
    src(nm, tag, MNS, agg + ': the hybrid side is read from the stored parts_b (the classical sets are fitted new).', REGQ, 'regime=')
    src(nm, tag, 'parts_b C2 (training subsample draw 0)', agg + ': hybrid side from parts_b, rows with a reduced training set, draw 0.', 'ntrain=<n> pools q 4 and 8', 'ntrain=')
    src(nm, tag, 'parts_b C3 (finding labels, q 4 to 12)', agg + ': hybrid side from parts_b, rows of the finding labels.', 'label=<label> pools q 4, 8, 12', 'label=')
src('xgb_contrasts.csv', 'XGB1', MAIN, 'aggregate_xgb.py:62 pairs the XGBoost fits with the stored parts_b rows; the only set arm is HB_alignf.', REGQ)
src('xgb_means.csv', '', MAIN, 'aggregate_xgb.py:103-104 regime means of the same rows.', REGQ)
src('c13_intervals.csv', 'C13 table, stored parts_b fits', MAIN, 'aggregate_r4.py:487-541 column t_mean_b from parts_b.', REGQ)
src('c13_intervals.csv', 'C13 scores-store rerun', 'parts_scores (code-identical rerun: C13, D20b, S18)', 'aggregate_r4.py:487-541 column estimate_store from the scores store.', REGQ)
src('d20b_noise.csv', 'D20b', 'parts_scores (code-identical rerun: C13, D20b, S18)', 'aggregate_r4b.py:149-156 column new.', REGQ)
src('s18_cells.csv', 'S18', 'parts_scores (code-identical rerun: C13, D20b, S18)', 'aggregate_r4.py:590-609 means over the runs of a regime.', 'mean over q 4, 8, 12; mean over q 64, 128, 256')
src('c2_contrasts.csv', '', 'parts_b C2 (training subsample draw 0)', 'aggregate_b.py:140-155.', 'ntrain=<n> pools q 4 and 8')
src('c3_contrasts.csv', '', 'parts_b C3 (finding labels, q 4 to 12)', 'aggregate_b.py:160-171.', 'label=<label> pools q 4, 8, 12')
src('b02_contrasts.csv', '', 'parts_b02 (finding labels, q 64 to 256)', 'aggregate_b02.py:21, 60-78.', 'q64-256 pools q 64, 128, 256')
src('c1_contrasts.csv', '', 'parts_b C1 (planted labels, q 4 to 12)', 'aggregate_b.py:124-137.', 'planted=<p> flip=<f> pools q 4, 8, 12')
src('p1_contrasts.csv', 'P1', 'parts_p1 (planted labels, q 64 to 256)', 'aggregate_neg.py:150-161.', 'pools q 64, 128, 256')
src('neg_contrasts.csv', 'N1', 'parts_neg (N1, labels permuted)', 'aggregate_neg.py:82-119.', REGQ)
src('neg_methods.csv', 'N1', 'parts_neg (N1, labels permuted)', 'aggregate_neg.py:87-95 means over all runs.', 'pools all six q and both encoders')
src('b01_cells.csv', 'B01', 'parts_b01 (public data, also the HB side of B01b)', 'aggregate_b01.py:24, 78-99.', PERQ)
src('b01b_cells.csv', '', 'parts_b01 (public data, also the HB side of B01b)', 'aggregate_b01b.py:59-92: HB side from the stored parts_b01 (fashion-mnist, q 64), classical sets C12 and C7m fitted new.', 'q64 is q 64')
src('ent_comparison.csv', 'C4', 'ent_all_results.csv (C4, seeds 0-19)', 'run_entangling.py:249-289 aggregate over parts_ent, which ent_all_results.csv holds in full (line 254).', PERQ + '; rows q = pooled pool q 64, 128, 256')
src('scale_comparison.csv', 'stage 2', 'parts_scale (stage 2), seeds 0-9', 'run_scale.py aggregate (10 seeds at the time; scale_all_results.csv).', PERQ)
src('comparison.csv', 'stage 1', 'parts (stage 1), seeds 0-9', 'run.py:235-261 aggregate (10 seeds at the time; all_results.csv).', PERQ)
src('samerule_stage1.csv', 'follow-up A same-rule/seeds 10-19', 'parts (stage 1), seeds 10-19', 'analyze_samerule.py:9-38 reads parts/res_*.csv.', 'mean over q 4, 8, 12')
src('samerule_stage1.csv', 'follow-up A same-rule/all 20', 'parts (stage 1), seeds 0-19', 'analyze_samerule.py:9-38.', 'mean over q 4, 8, 12')
for view, tag in (('follow-up A/confirmatory, seeds 10-19', 'seeds 10-19'), ('follow-up A/exploratory, all 20 seeds', 'seeds 0-19')):
    src('confirmatory_tests.csv', view, 'parts (stage 1), ' + tag, 'analyze_confirmatory.py:18, 56-61: stage1 candidates (H_cv_select, H_cka_weight; Q8_cv_select has no classical member) from parts/.', 'mean over q 4, 8, 12', 'mean over q 4')
    src('confirmatory_tests.csv', view, 'parts_scale (stage 2), ' + tag, 'analyze_confirmatory.py:18, 56-61: stage2 candidates (H7_cv_select, H7_cka_select; pqk_rule_cv is one kernel) from parts_scale/.', 'mean over q 64, 128, 256', 'mean over q 64')
src('x03_cells.csv', 'X03', 'parts_x03 (temporal split)', 'aggregate_r4.py:408-432 column temporal.', PERQ)
src('b33_contrasts.csv', 'B33', 'parts_b33 (SVC tolerance 1e-6, seeds 0 to 4)', 'aggregate_b33.py:12-30 column tol1e6.', PERQ)
src('l1_contrasts.csv', 'L1', 'parts_fixleak (L1, seeds 0 to 9)', 'aggregate_neg.py:220 on (L1 block); the only set arm is HB_alignf.', PERQ)
src('k09_cells.csv', 'K09', 'parts_k09 (K09)', 'aggregate_r4.py:235-245; the only set arm is HB_alignf.', 'q64, q256; small(8,12) pools q 8 and 12')
src('l55_cells.csv', 'L55', 'parts_l55 (L55 learned weights)', 'aggregate_r4.py:154-162: HB_mkl and H7_mkl are the methods HB_alignf and H7_alignf of parts_l55.', 'regime=q 4-12 pools q 4, 8, 12; q64 is q 64')
src('l56_cells.csv', 'L56 first run', 'parts_l56_pls (L56 first run) and parts_l56_lda (L56 first run)', 'aggregate_r4.py:183-211; the only set arm is HB_alignf.', 'small(4,8,12) pools q 4, 8, 12; q64; q128')
src('l56b_cells.csv', 'arm ', 'parts_l56b_fair (L56b, L56c) and parts_l56b_null (L56b, L56c)', 'aggregate_l56b.py:28, 91-99; the only set arm is HB_alignf.', 'small(4,8,12) pools q 4, 8, 12; q64; q128')
src('l56c_cells.csv', 'arm ', 'parts_l56c_rand (L56b, L56c), parts_l56c_pca (L56b, L56c); arm pls = parts_l56b_fair', 'aggregate_l56c.py:22-24, 70-75; the only set arm is HB_alignf.', 'small(4,8,12) pools q 4, 8, 12; q64; q128')
json.dump(SRC, open(os.path.join(HERE, 'selection_sources_G2.json'), 'w'), indent=1)

# ---------------------------------------------------------------- output 3: arms not at risk, or not stored
SAFE = [
    dict(arms=['Q8_avg', 'Q8_cka_select', 'Q8_cka_weight', 'Q8_cv_select'], tables=['comparison.csv', 'samerule_stage1.csv', 'confirmatory_tests.csv'],
         reason='the set Q8 holds eight fidelity kernels and no classical member (run.py:35, 173), so every pick and every weight is quantum'),
    dict(arms=['fid_cv', 'pqk_cv', 'pqk_bsp_cv', 'pqk_zz_cv', 'pqk_hwe_cv', 'pqk_b1_cv', 'pqk_rule_cv', 'fid_<circuit>_cv', 'pqk_<circuit>_*_cv', 'pqk_<circuit>_cvgrid', 'pqk1_*', 'pqk2_*', 'pqk3_cv', 'pqkR_cv', 'pqk_cv_ext'],
         tables=['b_contrasts.csv and every table built on parts_b', 'ent_comparison.csv', 'fam_comparison.csv', 'scale_comparison.csv', 'comparison.csv', 'p2_contrasts.csv', 'e1_contrasts.csv', 'e2_contrasts.csv', 'o08_cells.csv',
                 'o08b_cells.csv', 'w27_contrasts.csv'],
         reason='single-kernel arms: the cross-validation chooses the angle scale and the gamma multiplier of ONE quantum kernel (run_b.py:246-248, 261-269); no classical kernel is among the candidates'),
    dict(arms=['fid_b1', 'fid_rule', 'fid_exp', 'fid_exp_rule', 'pqk_med', 'pqk_rule', 'pqk_g1', 'pqk_g4', 'qsvm', 'fidT', 'pqkT', 'fid_ard', 'pqk_ard', 'krr_fid_cv', 'krr_pqk_cv'],
         tables=['b_contrasts.csv', 'rm1_contrasts.csv', 't07_cells.csv', 'l57_cells.csv', 'l57b_cells.csv', 'k09_cells.csv'], reason='one quantum kernel, nothing selected among kernels of different kinds'),
    dict(arms=['every arm of fam_comparison.csv (fid_tfi*, pqk_tfi*)'], tables=['fam_comparison.csv'], reason='the F1 Ising-chain run fits single quantum kernels only; fam_all_results.csv has no row of family set'),
    dict(arms=['HB_avg', 'H7_avg', 'H_avg', 'HE_avg', 'HEx_avg'], tables=['every table that reads them'],
         reason='plain average: every member, quantum and classical, has the same positive weight in every fit by the rule (run.py:114-115); the quantum members carry 4/7, 8/11 or 6/9 of the weight'),
    dict(arms=['HB_cvgrid', 'H7_alignf', 'H7_cka_select', 'H7_cv_select (follow-up B)'], tables=['b_contrasts.csv', 'b_means.csv', 'h2_contrasts.csv', 'neg_contrasts.csv', 'c1_contrasts.csv'],
         reason='not stored: aggregate_weights.py tabulates HB_alignf, HB_cka_select and HB_cv_select only, and parts_b is not tracked'),
    dict(arms=['HB_alignf', 'HB_cka_select', 'HB_cv_select', 'HB_mkl', 'H7_mkl outside the main table'],
         tables=['c2_contrasts.csv', 'c3_contrasts.csv', 'b02_contrasts.csv', 'c1_contrasts.csv', 'p1_contrasts.csv', 'neg_contrasts.csv', 'b01_cells.csv', 'b01b_cells.csv', 'x03_cells.csv', 'm22b_cells.csv (column new)',
                 'd20_cells.csv (column new)', 'b33_contrasts.csv', 'l1_contrasts.csv', 'c13_intervals.csv (estimate_store)', 'd20b_noise.csv', 's18_cells.csv', 'k09_cells.csv', 'l55_cells.csv', 'l56_cells.csv', 'l56b_cells.csv',
                 'l56c_cells.csv'],
         reason='not stored: the parts folders of these fits are not tracked and no tracked table holds their picks or weights; the rows are in selection_G2.csv with fits_not_stored = fits'),
    dict(arms=['C_*, C7_*, C7t_*, C7m_*, C9_*, C12_* and bar_cvsel'], tables=['all'], reason='classical comparators, not arms: their sets hold classical kernels only')]
json.dump(SAFE, open(os.path.join(HERE, 'selection_safe_G2.json'), 'w'), indent=1)

# ---------------------------------------------------------------- report on the console
def state(r):
    if r['fits_not_stored'] == r['fits']:
        return 'not stored'
    w = int(r['fits_with_a_quantum_member'])
    return 'every fit' if w == r['fits'] else ('no fit' if w == 0 else 'some fits')


print('rows', len(ROWS))
print('entangling run, rule cka_select and cv_select (fits with a classical pick / with a quantum pick):')
for r in ROWS:
    if r['fit_set'].startswith('ent_') and r['rule_kind'] == SEL:
        print('  %-16s q%-3d %-15s classical %2d quantum %2d | %s' % (r['encoder'], r['q'], r['arm'], r['fits_classical_only'], r['fits_with_a_quantum_member'], r['picks']))
tab = collections.Counter((rule_of(r['arm']), state(r)) for r in ROWS)
for rule in ('avg', 'alignf', 'cka_select', 'cka_weight', 'cv_select', 'cvgrid', 'mkl'):
    print('%-11s' % rule, {s: tab[(rule, s)] for s in ('every fit', 'some fits', 'no fit', 'not stored')})
st = collections.Counter((r['fit_set'].split(',')[0].split(' (')[0], rule_of(r['arm']), state(r)) for r in ROWS if state(r) != 'not stored' and rule_of(r['arm']) != 'avg')
for k in sorted(st):
    print('  ', k, st[k])
