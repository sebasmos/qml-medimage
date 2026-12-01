#!/usr/bin/env python3
"""repeat_facts_A.py: for every candidate pair of rows of the band and finding-label readers, whether the two rows hold
the same fits by the stored picks (amendment 9 of the census of stored contrasts).

  python3 -I repeat_facts_A.py TREE PAIRS OUT

TREE holds results/ (the result folders). PAIRS is the file of candidate pairs (one line per row and earlier row of the
same reader with the same cell key, number of seeds and difference). OUT gets one line per pair of the readers listed
in READERS below with same_seed_set = 1: the 18 columns of the pair unchanged, then
  picks_stored              yes, or no when a pick of a tuned or "best" model of the pair is in no tracked table
  same_picks_in_every_seed  yes or no (empty when picks_stored is no)
  seeds_with_another_pick   the seeds in which a side has another pick, separated by a space
  side_that_differs         quantum, classical, both (empty when the picks agree)
  stored_in                 the tracked tables and columns the picks were read from
  note                      what was compared on each side

Standard library only. Nothing is read outside TREE and PAIRS; no difference, sign or p value is written or printed
(the stored difference of the two rows is read only to check that the pair was mapped to the right table rows).

What a pick is, per model (read from the run and analysis scripts of each folder):
  tuned kernel SVM          the picked grid point (C, bandwidth) of the unit and seed, columns C and bw_label (bw in
                            picks.csv of the edges folder) of the per-unit table of the folder. Inside one run every
                            grid point of a unit is fitted once, so the same point is the same fit.
  best classical model      the picked candidate of the seed. No table stores it as a column per seed; it is the first
                            maximum of the stored inner-CV F1 (column cv_f1) of the candidates, PCA candidates before
                            full-embedding candidates, in the order logreg, svm_rbf, rf, hgb, mlp: the rule of the
                            analysis scripts (best_candidates, best_classical, build_cells). The script recomputes it
                            and STOPS if its counts over the seeds of a row differ from the column `picks` of that row.
  model at a fixed point    one fit per unit and seed, no pick: the same model name in the same unit is the same fit.

The script stops with an error if a pair of one of its readers cannot be mapped to exactly one kind of table row on
each side, if the mapped rows disagree with the pair (number of seeds, seed set, equal difference), or if a model of
the pair is not known to the reader.

Pooled tables of model means (readers G9-M01 to G9-M20, dictionary POOLED). A pairing is the mean of a quantum model
minus the mean of a classical model over every unit (cell and seed) of a pooled row: a label or all labels of a
tuning_summary table of the finding-label runs, a seed set of model_means.csv of the two-repetition band cells. Two
pairings are the same fits only if, on both sides, the pick is the same in EVERY unit of the row; the units and their
picks are read from the per-unit table of the same reading (the all_results table the cell readers use). For these
pairs same_picks_in_every_seed means "in every unit", and seeds_with_another_pick holds the number of units with
another pick and the first five as encoder/q/seed (label/encoder/q/seed for a row of all labels). The script stops if
the units found for the models of a pair are not the units of the pooled row (their number against the column units of
the table where it exists, the number of cells against the cell text, every cell with every seed of the seed set).
"""
import collections
import csv
import os
import sys

BC = ['logreg', 'svm_rbf', 'rf', 'hgb', 'mlp']
SEEDS = {'s0_9': tuple(range(10)), 's10_19': tuple(range(10, 20)), 'pooled20': tuple(range(20))}
SEED_SET_NAME = {'s0_9': 'seeds 0 to 9', 's10_19': 'seeds 10 to 19', 'pooled20': 'seeds 0 to 19'}
PAIR_COLUMNS = ['reader', 'declared_same_fits_within', 'means_only', 'same_seed_set', 'seed_set', 'seed_set_of_the_earlier_row', 'n_seeds', 'source_file', 'protocol',
                'data_or_label', 'encoder', 'cell', 'quantum_arm', 'comparator', 'metric', 'protocol_of_the_earlier_row', 'quantum_arm_of_the_earlier_row',
                'comparator_of_the_earlier_row']
NEW_COLUMNS = ['picks_stored', 'same_picks_in_every_seed', 'seeds_with_another_pick', 'side_that_differs', 'stored_in', 'note']
TOL = 1e-9

TQ = '2026-11_bands_tuned_quantum'
TQW = '2026-11_bands_tuned_quantum_widegrid'
B2 = '2026-11_bands_two_repetition'
B2W = '2026-11_bands_two_repetition_widegrid'
B2E = '2026-11_bands_two_repetition_edges'
FL = '2026-11_two_repetition_finding_labels'
FLW = '2026-11_two_repetition_finding_labels_widegrid'


class Stop(Exception):
    pass


class NotStored(Exception):
    pass


def is_quantum(name):
    return str(name).startswith(('r1_', 'r2_'))


def bw_value(v):
    try:
        return float(v)
    except ValueError:
        return v


# ------------------------------------------------------------------------------------------- tables of the tree
class Tree:
    def __init__(self, tree):
        self.res = os.path.join(tree, 'results')
        if not os.path.isdir(self.res):
            raise Stop(f'TREE holds no results folder: {tree}')
        self.cache = {}

    def read(self, rel):
        path = os.path.join(self.res, rel)
        if not os.path.exists(path):
            raise Stop(f'table not found in TREE: results/{rel}')
        with open(path, newline='', encoding='utf-8') as fh:
            for r in csv.DictReader(fh):
                yield r

    def units(self, rels, keycols, valcols):
        """{key: {column: text}} of one or several per-unit tables (kept until clear())."""
        k = (tuple(rels), tuple(keycols), tuple(valcols))
        if k not in self.cache:
            d = {}
            for rel in rels:
                for r in self.read(rel):
                    key = tuple(r[c] for c in keycols)
                    if key in d:
                        raise Stop(f'results/{rel}: two rows for {key}')
                    d[key] = {c: r[c] for c in valcols}
            self.cache[k] = d
        return self.cache[k]

    def clear(self):
        self.cache = {}


# ------------------------------------------------------------------------------------------- where the picks are, per folder
class Source:
    """Picks of the models of one reading. grid: model name -> (kernel, tables, key columns, key function, columns).
    fixed: models at a fixed point. best: tables and key functions of the candidates of the best classical model."""

    def __init__(self, tree, grid, fixed, best):
        self.tree, self.grid, self.fixed, self.best = tree, grid, fixed, best
        self.checked = set()

    def kind(self, model):
        if model.startswith('best:'):
            return 'best'
        if model in self.grid:
            return 'grid'
        if model in self.fixed:
            return 'fixed'
        raise Stop(f'model {model!r} is not known to the reader of this pair')

    def where(self, model):
        k = self.kind(model)
        if k == 'grid':
            kernel, rels, keycols, _, cols = self.grid[model]
            return f"{' + '.join('results/' + r for r in rels)} (columns {', '.join(cols)} of {model} by {', '.join(keycols)})"
        if k == 'best':
            rels = self.best['rels']
            return (f"{' + '.join('results/' + r for r in rels)} (column cv_f1 of the candidates pca:* and full:* by {', '.join(self.best['keycols'])}; "
                    f'first maximum, checked against the column picks of the cell table)')
        return f'{model}: one fit per unit and seed, no pick'

    def pick(self, model, row, seed):
        k = self.kind(model)
        if k == 'fixed':
            return ('fixed', model)
        if k == 'grid':
            kernel, rels, keycols, keyf, cols = self.grid[model]
            t = self.tree.units(rels, keycols, cols)
            key = keyf(row, seed, model)
            if key not in t:
                raise NotStored(f'no row {key} in {" + ".join(rels)}')
            v = t[key]
            if v[cols[0]] == '' or v[cols[1]] == '':
                raise NotStored(f'row {key} of {" + ".join(rels)} holds no {cols[0]} or {cols[1]}')
            return ('grid', kernel, float(v[cols[0]]), bw_value(v[cols[1]]))
        which = model[5:]
        if which not in ('pca', 'full', 'pool'):
            raise Stop(f'unknown candidate set {model!r}')
        t = self.tree.units(self.best['rels'], self.best['keycols'], ('cv_f1',))
        cand = []
        if which in ('pca', 'pool'):
            cand += [(self.best['pca'](row, seed, 'pca:' + c), 'pca:' + c) for c in BC]
        if which in ('full', 'pool'):
            cand += [(self.best['full'](row, seed, 'full:' + c), 'full:' + c) for c in BC]
        vals = []
        for key, name in cand:
            if key not in t or t[key]['cv_f1'] == '':
                raise NotStored(f'no inner-CV F1 of candidate {key} in {" + ".join(self.best["rels"])}')
            vals.append(float(t[key]['cv_f1']))
        best = max(vals)
        return ('best', cand[vals.index(best)][1])                      # the first maximum

    def check_picks_column(self, row):
        """The recomputed candidates of a row against its stored column `picks` (counts per candidate over the seeds)."""
        if not row['second'].startswith('best:') or row['_id'] in self.checked:
            return
        mine = collections.Counter(self.pick(row['second'], row, s)[1] for s in SEEDS[row['_seeds']])
        stored = {}
        for part in (row.get('picks') or '').split():
            name, _, n = part.rpartition('=')
            stored[name] = int(n)
        if dict(mine) != stored:
            raise Stop(f"{row['_file']}: the column picks of the row ({row['_key']}) does not agree with the candidates recomputed from the stored inner-CV F1")
        self.checked.add(row['_id'])


def tq_best(prep_of):
    """Candidates of the best classical model of the insurance band runs: the stored fits of results/2026-11_bands_tuned_quantum."""
    return {'rels': [f'{TQ}/all_results.csv', f'{TQ}/holdout_all_results.csv'], 'keycols': ['prep', 'model', 'q', 'seed', 'classifier'],
            'pca': lambda r, s, c: (prep_of(r), r['model'], r['q'], str(s), c), 'full': lambda r, s, c: ('full', r['model'], 'full', str(s), c)}


def source_edges(tree):
    quantum = ('quantum', [f'{B2E}/picks.csv'], ['prep', 'model', 'q', 'seed', 'grid'], lambda r, s, m: (r['prep'], r['model'], r['q'], str(s), m[3:]), ('C', 'bw'))
    rbf = ('rbf', [f'{B2W}/all_results.csv'], ['prep', 'model', 'q', 'seed', 'classifier'], lambda r, s, m: (r['prep'], r['model'], r['q'], str(s), m), ('C', 'bw_label'))
    grid = {f'r2_k{k}j{j}': quantum for k in range(4) for j in range(4)}
    grid.update({'rbf_wide': rbf, 'rbf_rep': rbf})
    return Source(tree, grid, set(), tq_best(lambda r: r['prep']))


def source_b2w(tree):
    f = lambda kernel: (kernel, [f'{B2W}/all_results.csv'], ['prep', 'model', 'q', 'seed', 'classifier'], lambda r, s, m: (r['prep'], r['model'], r['q'], str(s), m), ('C', 'bw_label'))
    grid = {'r2_wide': f('quantum'), 'r2_rep': f('quantum'), 'r2_base': f('quantum'), 'rbf_wide': f('rbf'), 'rbf_rep': f('rbf'), 'rbf_ext': f('rbf')}
    return Source(tree, grid, {'r2_C1', 'r2_C1_b0.25', 'svm_linear_bal', 'svm_rbf_bal'}, tq_best(lambda r: r['prep']))


def source_tq(tree):
    f = lambda kernel: (kernel, [f'{TQ}/all_results.csv', f'{TQ}/holdout_all_results.csv'], ['prep', 'model', 'q', 'seed', 'classifier'],
                        lambda r, s, m: (r['prep'], r['model'], r['q'], str(s), m), ('C', 'bw_label'))
    grid = {'q_tuned_ext': f('quantum'), 'q_tuned_base': f('quantum'), 'rbf_tuned_base': f('rbf'), 'rbf_tuned_ext': f('rbf')}
    return Source(tree, grid, {'q_C1_b1', 'q_C1_b0.25'}, tq_best(lambda r: r['prep']))


def source_tqw(tree):
    f = lambda kernel: (kernel, [f'{TQW}/all_results.csv'], ['prep', 'model', 'q', 'seed', 'classifier'], lambda r, s, m: (r['prep'], r['model'], r['q'], str(s), m), ('C', 'bw_label'))
    grid = {'q_wide': f('quantum'), 'q_rep': f('quantum'), 'q_base': f('quantum'), 'rbf_wide': f('rbf'), 'rbf_rep': f('rbf'), 'rbf_ext': f('rbf')}
    fixed = {'qsvm_bal', 'qsvm_bal_b0.25', 'qsvm_unbal', 'svm_linear_unbal', 'svm_linear_bal', 'svm_rbf_unbal', 'svm_rbf_bal'}
    return Source(tree, grid, fixed, tq_best(lambda r: r['prep']))


def source_b2(tree):
    f = lambda kernel: (kernel, [f'{B2}/all_results.csv', f'{B2}/holdout_all_results.csv'], ['model', 'q', 'seed', 'classifier'], lambda r, s, m: (r['model'], r['q'], str(s), m),
                        ('C', 'bw_label'))
    grid = {'r2_tuned': f('quantum'), 'r2_tuned_base': f('quantum'), 'svm_rbf_cv': f('rbf')}
    # analyze.py of the folder: TQ_PREP = 'transductive', the band-table arm of the stored candidates
    return Source(tree, grid, {'r2_C1', 'r1_C1', 'svm_linear_bal', 'svm_rbf_bal'}, tq_best(lambda r: 'transductive'))


def source_fl(units_file):
    def make(tree):
        f = lambda kernel: (kernel, [units_file], ['label', 'model', 'q', 'seed', 'classifier'], lambda r, s, m: (r['label'], r['model'], r['q'], str(s), m), ('C', 'bw_label'))
        grid = {'r2_tuned': f('quantum'), 'r2_g1': f('quantum'), 'r2_tuned_base': f('quantum'), 'svm_rbf_cv': f('rbf'), 'rbf_g1': f('rbf')}
        best = {'rels': [units_file], 'keycols': ['label', 'model', 'q', 'seed', 'classifier'],
                'pca': lambda r, s, c: (r['label'], r['model'], r['q'], str(s), c), 'full': lambda r, s, c: (r['label'], r['model'], 'full', str(s), c)}
        return Source(tree, grid, {'r2_C1', 'r1_C1', 'svm_linear_bal', 'svm_rbf_bal'}, best)
    return make


# ------------------------------------------------------------------------------------------- the readers (census names of each table row)
def reader(file, keep, protocol, label, arm_map, comp_map, seeds, source):
    return dict(file=file, keep=keep, protocol=protocol, label=label, arm_map=arm_map, comp_map=comp_map, seeds=seeds, source=source)


def named(mapping, strict):
    def f(v):
        if v in mapping:
            return mapping[v]
        if strict:
            raise Stop(f'value {v!r} is not in the map of the reader')
        return v
    return f


READERS = {}
# stage 3a, band cells on the extended quantum grid (lca_readers_stage3.json, G8-01)
READERS['G8-01'] = reader(f'{B2E}/cells.csv', lambda r: r['family'] in ('W-rbf', 'Wq-rep', 'W-pool'),
                          lambda r: f"edges run, {r['seeds_set']}/{r['prep']}/grid {r['grid']}", lambda r: 'insurance', named({}, False),
                          named({'rbf_wide': 'svm_rbf_cv (wide grid)', 'rbf_rep': 'svm_rbf_cv (stored grid)', 'best:pool': 'best:pool'}, True), lambda r: r['seeds_set'], source_edges)
# stage 3a, finding labels with wide grids (G8-02 to G8-07)
G8_CONTRASTS = ('T-rbf', 'T-best', 'C1-rbf', 'C1-best', 'T-best-pca', 'T-best-full', 'G1-rbf', 'G1-best')
G8_COMP = {'svm_rbf_cv': 'svm_rbf_cv (wide grid)', 'rbf_g1': 'svm_rbf_cv (first-run grid)', 'best:pool': 'best:pool', 'best:pca': 'best:pca', 'best:full': 'best:full'}
for rid, prep, pre, words, key in (('G8-02', 'train_only', '', 'seeds 0 to 9', 's0_9'), ('G8-03', 'train_only', 'holdout_', 'seeds 10 to 19', 's10_19'),
                                   ('G8-04', 'train_only', 'pooled20_', '20 seeds pooled', 'pooled20'), ('G8-05', 'transductive', '', 'seeds 0 to 9', 's0_9'),
                                   ('G8-06', 'transductive', 'holdout_', 'seeds 10 to 19', 's10_19'), ('G8-07', 'transductive', 'pooled20_', '20 seeds pooled', 'pooled20')):
    READERS[rid] = reader(f'{FLW}/{prep}_{pre}cells.csv', lambda r: r['contrast'] in G8_CONTRASTS, lambda r, w=words, p=prep: f'wide-grid run, {w}/{p}', lambda r: r['label'],
                          named({}, False), named(G8_COMP, True), lambda r, k=key: k, source_fl(f'{FLW}/{prep}_{pre}all_results.csv'))
# stage 1, first finding-label run (lca_advantages.py, block "two-repetition map on the six finding labels")
for pre, words, key in (('', 'seeds 0 to 9', 's0_9'), ('holdout_', 'seeds 10 to 19', 's10_19'), ('pooled20_', '20 seeds pooled', 'pooled20')):
    READERS[f'S1:{FL}/{pre}cells.csv'] = reader(f'{FL}/{pre}cells.csv', lambda r: not is_quantum(r['second']), lambda r, w=words: w, lambda r: r['label'], named({}, False),
                                                named({}, False), lambda r, k=key: k, source_fl(f'{FL}/{pre}all_results.csv'))
# stage 1, two-repetition band cells of the wide-grid run (block "two-repetition band cells on the insurance label")
B_COMP = {'rbf_rep': 'svm_rbf_cv (stored grid)', 'rbf_wide': 'svm_rbf_cv (wide grid)', 'svm_linear_bal': 'svm_linear_bal', 'svm_rbf_bal': 'svm_rbf_bal', 'best:pool': 'best:pool',
          'best:pca': 'best:pca', 'best:full': 'best:full'}
for name in ('stored_families_cells.csv', 'cells.csv'):
    READERS[f'S1:{B2W}/{name}'] = reader(f'{B2W}/{name}', lambda r: is_quantum(r['first']) and not is_quantum(r['second']), lambda r: f"{r['seeds_set']}/{r['prep']}",
                                         lambda r: 'insurance', named({}, False), named(B_COMP, True), lambda r: r['seeds_set'], source_b2w)
# stage 2, tuned one-repetition band cells (lca_readers_stage2.json, G5-34, G5-39, G5-44)
TQ_ARM = {'q_tuned_ext': 'qsvm_tuned (30-point grid)', 'q_tuned_base': 'qsvm_tuned (20-point grid)', 'q_C1_b1': 'qsvm_bal', 'q_C1_b0.25': 'qsvm_bal_b0.25'}
TQ_COMP = {'rbf_tuned_base': 'svm_rbf_cv (stored grid)', 'best:pool': 'best:pool', 'best:pca': 'best:pca', 'best:full': 'best:full'}
for rid, pre, words, key in (('G5-34', '', 'seeds 0 to 9', 's0_9'), ('G5-39', 'holdout_', 'seeds 10 to 19', 's10_19'), ('G5-44', 'pooled20_', 'seeds 0 to 19 pooled', 'pooled20')):
    READERS[rid] = reader(f'{TQ}/{pre}cells.csv', lambda r: r['family'] in ('T-rbf', 'T-pool', 'T-pca', 'T-full', 'Tb-rbf'), lambda r, w=words: f"{w}/{r['prep']}",
                          lambda r: 'insurance', named(TQ_ARM, True), named(TQ_COMP, True), lambda r, k=key: k, source_tq)
# stage 2, tuned one-repetition band cells on wide grids (G5-49)
TQW_ARM = {'q_wide': 'qsvm_tuned (42-point grid)', 'q_rep': 'qsvm_tuned (30-point grid)', 'qsvm_bal': 'qsvm_bal', 'qsvm_bal_b0.25': 'qsvm_bal_b0.25', 'qsvm_unbal': 'qsvm_unbal'}
TQW_COMP = {'rbf_wide': 'svm_rbf_cv (wide grid)', 'rbf_rep': 'svm_rbf_cv (stored grid)', 'best:pool': 'best:pool', 'svm_linear_unbal': 'svm_linear_unbal',
            'svm_linear_bal': 'svm_linear_bal', 'svm_rbf_unbal': 'svm_rbf_unbal', 'svm_rbf_bal': 'svm_rbf_bal'}
READERS['G5-49'] = reader(f'{TQW}/cells.csv', lambda r: r['family'] in ('W-rbf', 'R-rbf', 'Wq-rep', 'U-rbfw', 'U025-rbfw'), lambda r: f"widegrid run, {r['seeds_set']}/{r['prep']}",
                          lambda r: 'insurance', named(TQW_ARM, True), named(TQW_COMP, True), lambda r: r['seeds_set'], source_tqw)
# stage 2, parent two-repetition band run (G5-54, G5-60, G5-66)
B2_FAMILIES = ('B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'C1-pca', 'C1-full', 'C1-pooled', 'Ct-pca', 'Ct-full', 'Ct-pooled', 'S-B6-base', 'S-Ct-pooled-base')
B2_COMP = {'svm_linear_bal': 'svm_linear_bal', 'svm_rbf_bal': 'svm_rbf_bal', 'svm_rbf_cv': 'svm_rbf_cv (stored grid)', 'best:pool': 'best:pool', 'best:pca': 'best:pca',
           'best:full': 'best:full'}
for rid, pre, words, key in (('G5-54', '', 'seeds 0 to 9', 's0_9'), ('G5-60', 'holdout_', 'seeds 10 to 19', 's10_19'), ('G5-66', 'pooled20_', 'seeds 0 to 19 pooled', 'pooled20')):
    READERS[rid] = reader(f'{B2}/{pre}cells.csv', lambda r: r['family'] in B2_FAMILIES, lambda r, w=words: f'{w}/transductive', lambda r: 'insurance', named({}, False),
                          named(B2_COMP, True), lambda r, k=key: k, source_b2)


# ------------------------------------------------------------------------------------------- pooled tables of model means (lca_readers_stage3b.json, G9-M01 to G9-M20)
# A pairing is the mean of one quantum model minus the mean of one classical model over every unit (cell and seed) that
# the pooled row holds. Two pairings are the same fits only if, on both sides, the pick is the same in EVERY unit of the
# row. The units and their picks are read from the per-unit table of the same reading (the table of the cell readers).
def source_b2w_pooled(tree):
    f = lambda kernel: (kernel, [f'{B2W}/all_results.csv'], ['prep', 'model', 'q', 'seed', 'classifier'], lambda r, s, m: (r['prep'], r['model'], r['q'], str(s), m), ('C', 'bw_label'))
    grid = {'r2_wide': f('quantum'), 'r2_rep': f('quantum'), 'r2_base': f('quantum'), 'rbf_wide': f('rbf'), 'rbf_rep': f('rbf'), 'rbf_ext': f('rbf')}
    fixed = {'r2_C1', 'r2_C1_b0.25', 'r2_C1_unweighted', 'svm_linear_bal', 'svm_rbf_bal', 'logreg_bal', 'svm_linear_unbal', 'svm_rbf_unbal'}
    return Source(tree, grid, fixed, tq_best(lambda r: r['prep']))


def pooled(file, keep, group, value_col, protocol, label, encoder, cell, comp_map, quantum, classical, metric, seeds, source, units_file, units_keycols, in_group, show):
    return dict(file=file, keep=keep, group=group, value_col=value_col, protocol=protocol, label=label, encoder=encoder, cell=cell, comp_map=comp_map, quantum=quantum,
                classical=classical, metric=metric, seeds=seeds, source=source, units_file=units_file, units_keycols=units_keycols, in_group=in_group, show=show)


POOLED = {}
FL_KEYCOLS = ['label', 'model', 'q', 'seed', 'classifier']
FL_IN = lambda k, g: g == 'all labels' or k['label'] == g
FL_SHOW = lambda k, g: (f"{k['label']}/" if g == 'all labels' else '') + f"{k['model']}/q{k['q']}/{k['seed']}"
# finding labels with wide grids: item mean_test_f1_all_cells of the six tuning_summary tables (G9-M01 to G9-M06)
G9W_COMP = {'svm_rbf_cv': 'svm_rbf_cv (wide grid)', 'rbf_g1': 'svm_rbf_cv (first-run grid)', 'svm_rbf_bal': 'svm_rbf_bal'}
for rid, prep, pre, words, key in (('G9-M01', 'train_only', '', 'seeds 0 to 9', 's0_9'), ('G9-M02', 'train_only', 'holdout_', 'seeds 10 to 19', 's10_19'),
                                   ('G9-M03', 'train_only', 'pooled20_', '20 seeds pooled', 'pooled20'), ('G9-M04', 'transductive', '', 'seeds 0 to 9', 's0_9'),
                                   ('G9-M05', 'transductive', 'holdout_', 'seeds 10 to 19', 's10_19'), ('G9-M06', 'transductive', 'pooled20_', '20 seeds pooled', 'pooled20')):
    POOLED[rid] = pooled(f'{FLW}/{prep}_{pre}tuning_summary.csv', lambda r: r['item'] == 'mean_test_f1_all_cells', lambda r: r['label'], 'value',
                         lambda g, w=words, p=prep: f'wide-grid run, {w}/{p}', lambda g: g, 'all three encoders pooled',
                         lambda g: 'pooled over the 90 cells of the six labels' if g == 'all labels' else 'pooled over the 15 cells of the label', named(G9W_COMP, True),
                         ['r2_tuned', 'r2_C1', 'r2_g1'], ['svm_rbf_cv', 'svm_rbf_bal', 'rbf_g1'], 'f1', lambda g, k=key: k, source_fl(f'{FLW}/{prep}_{pre}all_results.csv'),
                         f'{FLW}/{prep}_{pre}all_results.csv', FL_KEYCOLS, FL_IN, FL_SHOW)
# first finding-label run: items mean_test_f1_all_cells and mean_test_auc_all_cells of its three tuning_summary tables (G9-M07 to G9-M12)
for rid, pre, words, key, metric in (('G9-M07', '', 'seeds 0 to 9', 's0_9', 'f1'), ('G9-M08', '', 'seeds 0 to 9', 's0_9', 'auc'), ('G9-M09', 'holdout_', 'seeds 10 to 19', 's10_19', 'f1'),
                                     ('G9-M10', 'holdout_', 'seeds 10 to 19', 's10_19', 'auc'), ('G9-M11', 'pooled20_', '20 seeds pooled', 'pooled20', 'f1'),
                                     ('G9-M12', 'pooled20_', '20 seeds pooled', 'pooled20', 'auc')):
    POOLED[rid] = pooled(f'{FL}/{pre}tuning_summary.csv', lambda r, m=metric: r['item'] == f'mean_test_{m}_all_cells', lambda r: r['label'], 'value', lambda g, w=words: w, lambda g: g,
                         'both encoders pooled', lambda g: 'pooled over the 60 cells of the six labels' if g == 'all labels' else 'pooled over the 10 cells of the label',
                         named({}, False), ['r2_tuned', 'r2_C1', 'r1_C1', 'r2_tuned_base'], ['svm_rbf_cv', 'svm_linear_bal', 'svm_rbf_bal'], metric, lambda g, k=key: k,
                         source_fl(f'{FL}/{pre}all_results.csv'), f'{FL}/{pre}all_results.csv', FL_KEYCOLS, FL_IN, FL_SHOW)
# two-repetition band cells of the wide-grid run: model_means.csv, one row per seed set and classifier (G9-M13 to G9-M20)
G9B_COMP = {'rbf_rep': 'svm_rbf_cv (stored grid)', 'rbf_wide': 'svm_rbf_cv (wide grid)', 'rbf_ext': 'svm_rbf_cv (extended grid)', 'svm_linear_bal': 'svm_linear_bal',
            'svm_rbf_bal': 'svm_rbf_bal', 'logreg_bal': 'logreg_bal', 'svm_linear_unbal': 'svm_linear_unbal', 'svm_rbf_unbal': 'svm_rbf_unbal'}
for rid, sets, prep, metric in (('G9-M13', ('s0_9', 's10_19'), 'train_only', 'f1'), ('G9-M14', ('pooled20',), 'train_only', 'f1'), ('G9-M15', ('s0_9', 's10_19'), 'train_only', 'auc'),
                                ('G9-M16', ('pooled20',), 'train_only', 'auc'), ('G9-M17', ('s0_9', 's10_19'), 'transductive', 'f1'), ('G9-M18', ('pooled20',), 'transductive', 'f1'),
                                ('G9-M19', ('s0_9', 's10_19'), 'transductive', 'auc'), ('G9-M20', ('pooled20',), 'transductive', 'auc')):
    POOLED[rid] = pooled(f'{B2W}/model_means.csv', lambda r, ss=sets: r['seeds_set'] in ss, lambda r: r['seeds_set'], f'mean_test_{metric}_{prep}', lambda g, p=prep: f'{g}/{p}',
                         lambda g: 'insurance', 'all three encoders pooled', lambda g: 'pooled over the 15 cells (3 encoders x 5 q)', named(G9B_COMP, True),
                         ['r2_rep', 'r2_C1', 'r2_C1_b0.25', 'r2_C1_unweighted', 'r2_wide', 'r2_base'],
                         ['rbf_rep', 'svm_linear_bal', 'svm_rbf_bal', 'logreg_bal', 'svm_linear_unbal', 'svm_rbf_unbal', 'rbf_wide', 'rbf_ext'], metric, lambda g: g, source_b2w_pooled,
                         f'{B2W}/all_results.csv', ['prep', 'model', 'q', 'seed', 'classifier'], lambda k, g, p=prep: k['prep'] == p, lambda k, g: f"{k['model']}/q{k['q']}/{k['seed']}")


def pooled_index(tree, spec):
    """Census names -> pairings of one pooled reader: every quantum model with every classical model of a group (label, or seed set)."""
    groups = collections.OrderedDict()
    for r in tree.read(spec['file']):
        if not spec['keep'](r):
            continue
        d = groups.setdefault(spec['group'](r), {})
        if r['classifier'] in d:
            raise Stop(f"results/{spec['file']}: two rows for {spec['group'](r)}, {r['classifier']}")
        d[r['classifier']] = r
    index = {}
    for g, d in groups.items():
        if spec['seeds'](g) not in SEEDS:
            raise Stop(f"results/{spec['file']}: unknown seed set {spec['seeds'](g)!r}")
        for qm in spec['quantum']:
            for cm in spec['classical']:
                if qm not in d or cm not in d:
                    continue
                key = (spec['protocol'](g), spec['label'](g), spec['encoder'], spec['cell'](g), qm, spec['comp_map'](cm), spec['metric'])
                if key in index:
                    raise Stop(f"results/{spec['file']}: two pairings with the names {' | '.join(key)}")
                try:
                    delta = float(d[qm][spec['value_col']]) - float(d[cm][spec['value_col']])
                except ValueError:
                    raise Stop(f"results/{spec['file']}: no mean in column {spec['value_col']} for {' | '.join(key)}")
                index[key] = dict(group=g, q=qm, c=cm, delta=delta, seeds=spec['seeds'](g), stated=[d[qm].get('units', ''), d[cm].get('units', '')], key=' | '.join(key))
    return index


def pooled_units(tree, spec, group, seeds, model):
    """The units (cell and seed) of one model in the per-unit table of the reading, for the group of the pooled row."""
    t = tree.units([spec['units_file']], spec['units_keycols'], ('C', 'bw_label'))
    out = {}
    for key in t:
        k = dict(zip(spec['units_keycols'], key))
        if k['classifier'] != model or k['q'] == 'full' or int(k['seed']) not in seeds or not spec['in_group'](k, group):
            continue
        out[tuple(v for c, v in k.items() if c != 'classifier')] = k
    return out


def pooled_side(src, spec, name_a, name_b, units, label):
    ka, kb = src.kind(name_a), src.kind(name_b)
    if ka != kb:
        raise Stop(f'a pair compares {name_a} with {name_b}: a tuned, a fixed and a best model on one side cannot be compared by their picks')
    differ = [u for u in units if src.pick(name_a, u, int(u['seed'])) != src.pick(name_b, u, int(u['seed']))]
    if ka == 'fixed':
        text = f'{label}: {name_a} in both pairings, one fit per unit' if name_a == name_b else f'{label}: {name_a} and {name_b} are two models at fixed points'
    elif name_a == name_b:
        text = f'{label}: {name_a} in both pairings, the same stored pick in every unit'
    else:
        text = f'{label}: picked grid point of {name_a} against {name_b}, unit by unit'
    return differ, text


def pooled_reader(tree, rid, items, out):
    """The pairs of one pooled reader; fills out[i] and returns the counts."""
    spec = POOLED[rid]
    index = pooled_index(tree, spec)
    src = spec['source'](tree)
    t = collections.Counter()
    for i, p in items:
        t['pairs of the reader in PAIRS'] += 1
        if p['same_seed_set'] != '1':
            t['left out: same_seed_set is not 1'] += 1
            continue
        if p['source_file'] != spec['file']:
            raise Stop(f"reader {rid}: source file {p['source_file']} of a pair is not the file of the reader ({spec['file']})")
        common = (p['data_or_label'], p['encoder'], p['cell'])
        ka = (p['protocol'],) + common + (p['quantum_arm'], p['comparator'], p['metric'])
        kb = (p['protocol_of_the_earlier_row'],) + common + (p['quantum_arm_of_the_earlier_row'], p['comparator_of_the_earlier_row'], p['metric'])
        for k, what in ((ka, 'pairing'), (kb, 'earlier pairing')):
            if k not in index:
                raise Stop(f'reader {rid}: no table rows for the {what} of a pair: {" | ".join(k)}')
        a, b = index[ka], index[kb]
        if ka == kb:
            raise Stop(f"reader {rid}: the two pairings of a pair are one pairing: {a['key']}")
        if a['group'] != b['group'] or a['seeds'] != b['seeds'] or int(float(p['n_seeds'])) != len(SEEDS[a['seeds']]):
            raise Stop(f"reader {rid}: group or seeds of the table rows and of the pair disagree: {a['key']}")
        for col in ('seed_set', 'seed_set_of_the_earlier_row'):
            if p[col] and p[col] != SEED_SET_NAME[a['seeds']]:
                raise Stop(f"reader {rid}: {col} of the pair ({p[col]}) is not the seed set of the table rows ({SEED_SET_NAME[a['seeds']]}): {a['key']}")
        if abs(a['delta'] - b['delta']) > TOL:
            raise Stop(f"reader {rid}: the two pairings of a pair do not hold an equal difference, the pair is not mapped: {a['key']}")
        seeds = SEEDS[a['seeds']]
        per_model = {m: pooled_units(tree, spec, a['group'], seeds, m) for m in {a['q'], a['c'], b['q'], b['c']}}
        ref = per_model[a['q']]
        if not ref or any(set(u) != set(ref) for u in per_model.values()):
            raise Stop(f"reader {rid}: the models of a pair do not have the same units in results/{spec['units_file']}: {a['key']}")
        order = sorted(ref, key=lambda k: tuple(int(v) if v.lstrip('-').isdigit() else v for v in k))
        units = [ref[k] for k in order]
        cells = {tuple(v for c, v in u.items() if c not in ('seed', 'classifier')) for u in units}
        stated = [int(float(x)) for x in a['stated'] + b['stated'] if x != '']
        first_number = [int(w) for w in p['cell'].split() if w.isdigit()][:1]
        if len(units) != len(cells) * len(seeds) or any(x != len(units) for x in stated) or (first_number and first_number[0] != len(cells)):
            raise Stop(f"reader {rid}: the units found in results/{spec['units_file']} ({len(units)} units, {len(cells)} cells) are not those of the pooled row: {a['key']}")
        try:
            dq, tq_ = pooled_side(src, spec, a['q'], b['q'], units, 'quantum')
            dc, tc_ = pooled_side(src, spec, a['c'], b['c'], units, 'classical')
        except NotStored as e:
            out[i] = [p[c] for c in PAIR_COLUMNS] + ['no', '', '', '', '', f'pick not stored: {e}']
            t['no pick stored'] += 1
            continue
        ids = {id(u) for u in dq} | {id(u) for u in dc}
        other = [u for u in units if id(u) in ids]
        which = 'both' if (dq and dc) else 'quantum' if dq else 'classical' if dc else ''
        where = f"quantum: {src.where(a['q'])}" + ('' if a['q'] == b['q'] else f" and {b['q']}") + f"; classical: {src.where(a['c'])}" + ('' if a['c'] == b['c'] else f" and {b['c']}")
        listed = '' if not other else f"{len(other)} of {len(units)} units: " + ' '.join(spec['show'](u, a['group']) for u in other[:5]) + (' ...' if len(other) > 5 else '')
        note = f"pooled row of {len(units)} units ({len(cells)} cells x {len(seeds)} seeds), same picks asked in every unit; {tq_}; {tc_}"
        out[i] = [p[c] for c in PAIR_COLUMNS] + ['yes', 'no' if other else 'yes', listed, which, where, note]
        t['examined'] += 1
        t['same picks in every seed' if not other else 'another pick in some seed'] += 1
        if other:
            t['another pick: ' + which + ' side'] += 1
    return t


def cell_index(tree, spec):
    """Census names -> table rows of one reader: (protocol, label, encoder, cell, arm, comparator, metric)."""
    index = collections.defaultdict(list)
    for i, r in enumerate(tree.read(spec['file'])):
        if not spec['keep'](r):
            continue
        seeds = spec['seeds'](r)
        if seeds not in SEEDS:
            raise Stop(f"results/{spec['file']}: unknown seed set {seeds!r}")
        key = (spec['protocol'](r), spec['label'](r), r['model'], 'q' + r['q'], spec['arm_map'](r['first']), spec['comp_map'](r['second']), r['metric'])
        row = {c: r[c] for c in ('first', 'second', 'model', 'q', 'metric', 'n_seeds', 'picks', 'prep', 'label', 'grid') if c in r}
        row.update(_id=i, _seeds=seeds, _delta=float(r['delta_mean']), _file='results/' + spec['file'], _key=' | '.join(key))
        index[key].append(row)
    return index


def one_row(index, key, what, reader_id):
    rows = index.get(key, [])
    if not rows:
        raise Stop(f'reader {reader_id}: no table row for the {what} of a pair: {" | ".join(key)}')
    first = rows[0]
    for r in rows[1:]:
        if any(r.get(c) != first.get(c) for c in ('first', 'second', 'prep', 'label', 'grid', '_seeds', 'n_seeds')) or abs(r['_delta'] - first['_delta']) > TOL:
            raise Stop(f'reader {reader_id}: several different table rows for the {what} of a pair: {" | ".join(key)}')
    return first


def side(src, name_a, row_a, name_b, row_b, seeds, label):
    """Seeds with another pick on one side, and the sentence of the note."""
    ka, kb = src.kind(name_a), src.kind(name_b)
    if {ka, kb} in ({'grid', 'fixed'}, {'best', 'fixed'}, {'grid', 'best'}):
        raise Stop(f'a pair compares {name_a} with {name_b}: a tuned, a fixed and a best model on one side cannot be compared by their picks')
    differ = [s for s in seeds if src.pick(name_a, row_a, s) != src.pick(name_b, row_b, s)]
    if ka == 'fixed':
        text = f'{label}: {name_a} in both rows, one fit per unit and seed' if name_a == name_b else f'{label}: {name_a} and {name_b} are two models at fixed points'
    elif name_a == name_b:
        text = f'{label}: {name_a} in both rows, the same stored {"candidates" if ka == "best" else "pick"}'
    elif ka == 'best':
        text = f'{label}: picked candidate of {name_a} against {name_b}, seed by seed'
    else:
        text = f'{label}: picked grid point of {name_a} against {name_b}, seed by seed'
    return differ, text


def main(tree_path, pairs_path, out_path):
    tree = Tree(tree_path)
    with open(pairs_path, newline='', encoding='utf-8') as fh:
        rd = csv.DictReader(fh)
        if rd.fieldnames != PAIR_COLUMNS:
            raise Stop(f'PAIRS does not have the 18 expected columns: {rd.fieldnames}')
        pairs = [p for p in rd if p['reader'] in READERS or p['reader'] in POOLED]
    by_reader = collections.OrderedDict()
    for i, p in enumerate(pairs):
        by_reader.setdefault(p['reader'], []).append(i)
    out = [None] * len(pairs)
    summary = []
    for rid, idx in by_reader.items():
        if rid in POOLED:                                               # pooled tables of model means: same picks asked in every unit of the row
            summary.append((rid, POOLED[rid]['file'], pooled_reader(tree, rid, [(i, pairs[i]) for i in idx], out)))
            tree.clear()
            continue
        spec = READERS[rid]
        index = cell_index(tree, spec)
        src = spec['source'](tree)
        t = collections.Counter()
        for i in idx:
            p = pairs[i]
            t['pairs of the reader in PAIRS'] += 1
            if p['same_seed_set'] != '1':
                t['left out: same_seed_set is not 1'] += 1
                continue
            if p['source_file'] != spec['file']:
                raise Stop(f"reader {rid}: source file {p['source_file']} of a pair is not the file of the reader ({spec['file']})")
            common = (p['data_or_label'], p['encoder'], p['cell'])
            a = one_row(index, (p['protocol'],) + common + (p['quantum_arm'], p['comparator'], p['metric']), 'row', rid)
            b = one_row(index, (p['protocol_of_the_earlier_row'],) + common + (p['quantum_arm_of_the_earlier_row'], p['comparator_of_the_earlier_row'], p['metric']), 'earlier row', rid)
            if a['_id'] == b['_id']:
                raise Stop(f"reader {rid}: the two rows of a pair are one table row: {a['_key']}")
            if a['_seeds'] != b['_seeds'] or not (int(float(a['n_seeds'])) == int(float(b['n_seeds'])) == int(float(p['n_seeds'])) == len(SEEDS[a['_seeds']])):
                raise Stop(f"reader {rid}: seeds of the table rows and of the pair disagree: {a['_key']}")
            for col in ('seed_set', 'seed_set_of_the_earlier_row'):
                if p[col] and p[col] != SEED_SET_NAME[a['_seeds']]:
                    raise Stop(f"reader {rid}: {col} of the pair ({p[col]}) is not the seed set of the table row ({SEED_SET_NAME[a['_seeds']]}): {a['_key']}")
            if abs(a['_delta'] - b['_delta']) > TOL:
                raise Stop(f"reader {rid}: the two table rows of a pair do not hold an equal difference, the pair is not mapped: {a['_key']}")
            seeds = SEEDS[a['_seeds']]
            try:
                src.check_picks_column(a)
                src.check_picks_column(b)
                dq, tq_ = side(src, a['first'], a, b['first'], b, seeds, 'quantum')
                dc, tc_ = side(src, a['second'], a, b['second'], b, seeds, 'classical')
            except NotStored as e:
                out[i] = [p[c] for c in PAIR_COLUMNS] + ['no', '', '', '', '', f'pick not stored: {e}']
                t['no pick stored'] += 1
                continue
            other = sorted(set(dq) | set(dc))
            which = 'both' if (dq and dc) else 'quantum' if dq else 'classical' if dc else ''
            where = f"quantum: {src.where(a['first'])}" + ('' if a['first'] == b['first'] else f" and {b['first']}") + \
                    f"; classical: {src.where(a['second'])}" + ('' if a['second'] == b['second'] else f" and {b['second']}")
            out[i] = [p[c] for c in PAIR_COLUMNS] + ['yes', 'no' if other else 'yes', ' '.join(str(s) for s in other), which, where, f'{tq_}; {tc_}']
            t['examined'] += 1
            t['same picks in every seed' if not other else 'another pick in some seed'] += 1
            if other:
                t['another pick: ' + which + ' side'] += 1
        summary.append((rid, spec['file'], t))
        tree.clear()
    with open(out_path, 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh, lineterminator='\n')
        w.writerow(PAIR_COLUMNS + NEW_COLUMNS)
        for row in out:
            if row is not None:
                w.writerow(row)
    missing = [rid for rid in list(READERS) + list(POOLED) if rid not in by_reader]
    print('reader | table | pairs in PAIRS | examined | same picks in every seed | another pick in some seed (quantum, classical, both) | no pick stored | left out (other seed set)')
    for rid, f, t in summary:
        print(f"{rid} | results/{f} | {t['pairs of the reader in PAIRS']} | {t['examined']} | {t['same picks in every seed']} | {t['another pick in some seed']} "
              f"({t['another pick: quantum side']}, {t['another pick: classical side']}, {t['another pick: both side']}) | {t['no pick stored']} | {t['left out: same_seed_set is not 1']}")
    tot = collections.Counter()
    for _, _, t in summary:
        tot.update(t)
    print(f"all | | {tot['pairs of the reader in PAIRS']} | {tot['examined']} | {tot['same picks in every seed']} | {tot['another pick in some seed']} "
          f"({tot['another pick: quantum side']}, {tot['another pick: classical side']}, {tot['another pick: both side']}) | {tot['no pick stored']} | {tot['left out: same_seed_set is not 1']}")
    print(f'readers of this script without a pair in PAIRS: {missing if missing else "none"}')
    print(f'lines written to OUT: {sum(1 for r in out if r is not None)}')


if __name__ == '__main__':
    if len(sys.argv) != 4:
        sys.exit('usage: python3 -I repeat_facts_A.py TREE PAIRS OUT')
    try:
        main(sys.argv[1], sys.argv[2], sys.argv[3])
    except Stop as e:
        sys.exit(f'ERROR: {e}')
