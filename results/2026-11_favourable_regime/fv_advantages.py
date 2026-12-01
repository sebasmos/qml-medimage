#!/usr/bin/env python
"""
fv_advantages.py -- results/2026-11_favourable_regime, Part B of RUNBOOK.md (section 8): one table of
every stored cell where the quantum model (or a hybrid containing the quantum kernel) is nominally
ahead of a classical comparator, with family size and Holm value.

  python fv_advantages.py

Reads ONLY tracked aggregate CSVs under results/ (no per-row file, no refit).  Writes
advantages_cells.csv (every contrast row read, normalised), advantages_families.csv (one row per
family), advantages_survivors.csv (nominal leads with Holm-adjusted two-sided p below 0.05) and
advantages.md.

Family (RUNBOOK section 8) = all cells of the same contrast (same quantum arm, same comparator, same
metric, same protocol where the source has one) in the same source file.  p = stored exact two-sided
sign-flip p; where the source stores a one-sided sign-flip p only, two-sided = min(1, 2 x one-sided)
(the sign-flip null is symmetric).  Sources that store an interval and no p are listed with the
interval and no Holm value.
"""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
ALPHA = 0.05
QUANTUM_PREFIX = ('fid_', 'pqk_', 'HB_', 'H7_', 'qsvm')
ROWS = []
NOTES = {}


def holm(p):
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = np.where(~np.isnan(p))[0]
    m = len(ok)
    order = ok[np.argsort(p[ok], kind='stable')]
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[j]))
        out[j] = run
    return out


def comparator_class(name):
    n = str(name).lower()
    if 'best' in n or 'oracle' in n:
        return 'best tuned classical set'
    if any(k in n for k in ['_cv', 'tuned', 'cvsel', 'cvgrid', 'c7', 'c12']):
        return 'tuned or matched classical'
    if 'unbal' in n:
        return 'untuned, unweighted'
    return 'untuned'


def add(source, experiment, data, encoder, cell, qarm, comp, metric, n, delta, p_two=np.nan, p_kind='',
        lo=np.nan, hi=np.nan, holm_stored=np.nan, protocol='', note=''):
    ROWS.append({'source_file': source, 'experiment': experiment, 'protocol': protocol, 'data_or_label': data,
                 'encoder': encoder, 'cell': str(cell), 'quantum_arm': qarm, 'comparator': comp,
                 'comparator_class': comparator_class(comp), 'metric': metric, 'n_seeds': n,
                 'delta_quantum_minus_comparator': delta, 'p_two_sided': p_two, 'p_kind': p_kind,
                 'interval_lo': lo, 'interval_hi': hi, 'holm_stored_in_source': holm_stored, 'note': note})


def rd(rel):
    path = os.path.join(RES, rel)
    if not os.path.exists(path):
        NOTES[rel] = 'MISSING'
        return None
    return pd.read_csv(path)


def is_q(name):
    return str(name).startswith(QUANTUM_PREFIX)


TWO = 'stored exact two-sided sign-flip'
ONE = '2 x stored one-sided sign-flip'

# ---- MIMIC bands (clean embeddings, seeds 0 to 9)
f = '2026-11_rerun_v2/comparison.csv'
d = rd(f)
if d is not None:
    for r in d.itertuples():
        if is_q(r.baseline):
            continue  # quantum against quantum (class weighting, scaling) is not a lead over a classical model
        add(f, 'MIMIC insurance, bands A and B', 'insurance', r.model, f'q{r.q}', r.qsvm, r.baseline, 'F1', r.n_seeds,
            r.delta_mean, r.p_signflip_two_sided, TWO)

f = '2026-11_method_best_classical/comparison.csv'
d = rd(f)
if d is not None:
    for r in d.itertuples():
        add(f, 'MIMIC insurance, band C', 'insurance', r.model, f'q{r.q}', r.qsvm,
            f'best classical ({r.candset} set, {"CV" if r.selection == "cv" else "oracle"} selection)', 'F1', r.n_seeds,
            r.delta_mean, r.p_signflip_two_sided, TWO, protocol=f'{r.candset}/{r.selection}')

# ---- encoder screen (MedGemma and the other encoders)
f = '2026-11_extract/summary.csv'
d = rd(f)
if d is not None:
    for r in d.to_dict('records'):
        for c in ['lin', 'rbf']:
            add(f, 'Encoder screen, insurance', 'insurance', r['set'], f"q{r['q']}", 'qsvm', c, 'F1', r['n_seeds'],
                r[f'qsvm_vs_{c}_delta_mean'], r[f'qsvm_vs_{c}_p_signflip_two_sided'], TWO)

# ---- other labels on MIMIC
for f, exp in [('2026-11_method_chexpert_labels/comparison.csv', 'MIMIC, CheXpert finding labels'),
               ('2026-11_method_comorbidity_labels/comparison.csv', 'MIMIC, comorbidity labels')]:
    d = rd(f)
    if d is not None:
        for r in d.itertuples():
            add(f, exp, r.label, r.model, f'q{r.q}', r.qsvm, r.baseline, 'F1', r.n_seeds, r.delta_mean,
                r.p_signflip_two_sided, TWO, holm_stored=getattr(r, 'p_sf_holm', np.nan))
f = '2026-11_tier3_labels/labels_comparison.csv'
d = rd(f)
if d is not None:
    for r in d.itertuples():
        add(f, 'MIMIC, demographic labels (v1 folder)', r.label, r.model, f'q{r.q}', 'qsvm_bal', r.baseline, 'F1', r.n_seeds,
            r.delta_f1_mean, r.p_signflip_two_sided, TWO,
            note='5 seeds; MedSigLIP rows use the legacy mixed folder; superseded by tier3_labels_v2 when it exists')
f = '2026-11_tier3_labels/tier3_comparison.csv'
d = rd(f)
if d is not None:
    for r in d.itertuples():
        add(f, 'MIMIC insurance, tuned quantum (v1 folder)', 'insurance', r.model, f'q{r.q}', 'qsvm_tuned', r.baseline, 'F1',
            r.n_seeds, r.delta_f1_mean, r.p_signflip_two_sided, TWO,
            note='MedSigLIP rows use the legacy mixed folder')

# ---- other datasets
f = '2026-11_method_chexpert_insurance/comparison.csv'
d = rd(f)
if d is not None:
    for r in d.itertuples():
        add(f, 'CheXpert insurance', 'insurance', r.model, f'q{r.q}', r.qsvm, r.baseline, r.metric, r.n_seeds, r.delta_mean,
            r.p_signflip_two_sided, TWO, protocol=f'band {r.band}')
f = '2026-11_method_uci_datasets/comparison.csv'
d = rd(f)
if d is not None:
    for r in d.itertuples():
        add(f, 'Ten public tabular datasets', r.dataset, 'none (tabular)', f'q{r.q} ({r.qkind})', r.qsvm, r.baseline, r.metric,
            r.n_seeds, r.delta, r.p_two, TWO, holm_stored=r.holm_two)
for f, exp in [('2026-11_method_mnist_fmnist/comparison.csv', 'MNIST and Fashion-MNIST'),
               ('2026-11_method_mnist_fmnist/big_comparison.csv', 'MNIST and Fashion-MNIST, larger N')]:
    d = rd(f)
    if d is not None:
        for r in d.itertuples():
            add(f, exp, r.task, 'none (pixels)', f'N{r.N} q{r.q}', r.qsvm, r.baseline, r.metric, r.n_seeds, r.delta, r.p_two,
                TWO, protocol=f'{r.protocol}/band {r.band}')

# ---- hybrid and projected kernel study (own registered families; stored Holm kept beside ours)
HK = '2026-11_method_hybrid_kernels_pqk'
for name, exp, cellcols in [('b_contrasts.csv', 'Hybrid study, main table', ['regime']),
                            ('c1_contrasts.csv', 'Hybrid study, C1 planted-signal controls', ['planted', 'flip']),
                            ('c2_contrasts.csv', 'Hybrid study, C2 small training sets', ['ntrain']),
                            ('c2c_contrasts.csv', 'Hybrid study, C2c small training sets, fresh draws', ['sample', 'ntrain']),
                            ('c3_contrasts.csv', 'Hybrid study, C3 six finding labels at q 4 to 12', ['label'])]:
    f = f'{HK}/{name}'
    d = rd(f)
    if d is None:
        continue
    for r in d.to_dict('records'):
        if not is_q(r['a']) or is_q(r['b']):
            continue
        cell = ' '.join(f'{c}={r[c]}' for c in cellcols)
        add(f, exp, 'insurance' if 'label' not in r else r['label'], r.get('model', ''), cell, r['a'], r['b'],
            r.get('metric', 'auc'), r['n_seeds'], r['mean_delta'], r['p'], TWO, r['lo90'], r['hi90'],
            holm_stored=r.get('p_holm', np.nan))
f = f'{HK}/b02_contrasts.csv'
d = rd(f)
if d is not None:
    for r in d.itertuples():
        if is_q(r.a) and not is_q(r.b):
            add(f, 'Hybrid study, B02 six finding labels at q 64 to 256', r.label, r.model, r.regime, r.a, r.b, 'auc', r.n_seeds,
                r.mean, min(1.0, 2 * r.p_better) if r.mean > 0 else min(1.0, 2 * (1 - r.p_better)) if r.p_better < 1 else 1.0,
                ONE, r.lo90, r.hi90, holm_stored=r.holm_better,
                note='stored Holm is one-sided over the 72 cells of reading 1')
f = f'{HK}/b01b_cells.csv'
d = rd(f)
if d is not None:
    for r in d.itertuples():
        if is_q(r.a) and not is_q(r.b):
            add(f, 'Hybrid study, B01b Fashion-MNIST 64 qubits', 'fashion-mnist', 'none (pixels)', 'q64', r.a, r.b, 'auc', r.n_seeds,
                r.mean, min(1.0, 2 * r.p_better) if r.mean > 0 else 1.0, ONE + ' (Monte Carlo, 200,000 draws)', r.lo90, r.hi90,
                holm_stored=r.holm_better, protocol=r.family,
                note='p for rows with a negative mean is set to 1 (one-sided p stored)')
for name, exp in [('l56b_cells.csv', 'Hybrid study, L56b supervised (PLS) reduction'),
                  ('l56c_cells.csv', 'Hybrid study, L56c random projection and PCA reduction')]:
    f = f'{HK}/{name}'
    d = rd(f)
    if d is not None:
        for r in d.to_dict('records'):
            a, b = [s.strip() for s in r['contrast'].split(' minus ')]
            if is_q(a) and not is_q(b):
                add(f, exp, 'insurance', r['model'], r['regime'], a, b, 'auc', r['seeds'], r['estimate'], np.nan,
                    'none stored (90 percent clustered interval)', r['lo90'], r['hi90'], protocol=f"arm {r['arm']}")

# ---- larger cohorts (S9): intervals, no p
S9 = '2026-11_method_larger_n/S9'
d = rd(f'{S9}/B_echo.csv')
if d is not None:
    for r in d.itertuples():
        add(f'{S9}/B_echo.csv', 'S9 echo cohort', r.label, r.encoder, f'd={r.d} N={r.N}', 'quantum (tuned)', 'rbf_tuned', 'auc',
            r.n_draws, r.gap_q_rbf, np.nan, 'none stored (two-level 90 percent interval)', r.gap_lo90, r.gap_hi90,
            note=f'C at grid edge: quantum {r.edge_quantum}, RBF {r.edge_rbf} (bandwidth edge shares); echo numbers await F4 or the S9 rerun')
        add(f'{S9}/B_echo.csv', 'S9 echo cohort', r.label, r.encoder, f'd={r.d} N={r.N}', 'quantum (tuned)', 'logreg_tuned', 'auc',
            r.n_draws, r.gap_q_logreg, np.nan, 'none stored (two-level 90 percent interval)', r.gap_q_logreg_lo90,
            r.gap_q_logreg_hi90, note='echo numbers await F4 or the S9 rerun')
d = rd(f'{S9}/A_covertype.csv')
if d is not None:
    for r in d.itertuples():
        add(f'{S9}/A_covertype.csv', 'S9 Covertype', 'covertype', 'none (tabular)', f'q{r.q}', 'quantum (tuned)', 'rbf_tuned', 'auc',
            r.n_draws, r.gap, np.nan, 'none stored (two-level 90 percent interval)', r.lo90_two_level, r.hi90_two_level)

d = rd(f'{S9}/C_fairness.csv')
if d is not None:
    for r in d.itertuples():
        add(f'{S9}/C_fairness.csv', 'S9 insurance, full embedding, 36,837-row pool', 'insurance', r.encoder, 'full embedding',
            'quantum (tuned)', f'best classical ({r.best_classical})', 'auc', 1, r.diff, np.nan,
            'none stored (90 percent test-row interval)', r.lo90, r.hi90)
f = '2026-11_method_larger_n/comparison.csv'
d = rd(f)
if d is not None:
    for r in d.to_dict('records'):
        for qa in ['qsvm_b1', 'qsvm_b0.25']:
            for c in ['rbf', 'linear', 'rbf_cv', 'logreg']:
                for met in ['f1', 'auc']:
                    k = f'gap_{qa}_minus_{c}_{met}'
                    if k in r:
                        add(f, 'Larger cohorts (PE and echo labels, N up to 8,000)', r['label'], r['encoder'], f"q{r['q']} N{r['N']}",
                            qa, c, met, r['n_draws'], r[k], r.get(f'{k}_p_signflip2', np.nan), TWO, r.get(f'{k}_ci_low', np.nan),
                            r.get(f'{k}_ci_high', np.nan))

df = pd.DataFrame(ROWS)
fam = ['source_file', 'protocol', 'quantum_arm', 'comparator', 'metric']
df['family_size'] = df.groupby(fam)['p_two_sided'].transform(lambda s: int(s.notna().sum()))
df['p_holm_family'] = df.groupby(fam)['p_two_sided'].transform(lambda s: holm(s.to_numpy()))
d_ = df.delta_quantum_minus_comparator
df['nominally_ahead'] = (d_ > 0).astype(int)
df['ahead_after_holm'] = ((d_ > 0) & (df.p_holm_family < ALPHA)).astype(int)
df['behind_after_holm'] = ((d_ < 0) & (df.p_holm_family < ALPHA)).astype(int)
df['ahead_after_both_holm'] = ((df.ahead_after_holm == 1) & (df.holm_stored_in_source.isna() | (df.holm_stored_in_source < ALPHA))).astype(int)
df['interval_above_0'] = ((d_ > 0) & (df.interval_lo > 0)).astype(int)
df['interval_below_0'] = ((d_ < 0) & (df.interval_hi < 0)).astype(int)
df.to_csv(os.path.join(HERE, 'advantages_cells.csv'), index=False)

g = df.groupby(['experiment'] + fam, sort=False)
F = g.agg(comparator_class=('comparator_class', 'first'), n_cells=('nominally_ahead', 'size'),
          family_size_with_p=('family_size', 'first'), nominally_ahead=('nominally_ahead', 'sum'),
          ahead_raw_p_lt_0_05=('p_two_sided', lambda s: 0), ahead_after_holm=('ahead_after_holm', 'sum'),
          behind_after_holm=('behind_after_holm', 'sum'), interval_above_0=('interval_above_0', 'sum'),
          interval_below_0=('interval_below_0', 'sum'), max_delta=('delta_quantum_minus_comparator', 'max'),
          min_delta=('delta_quantum_minus_comparator', 'min'), smallest_holm_p=('p_holm_family', 'min')).reset_index()
raw = df[(d_ > 0) & (df.p_two_sided < ALPHA)].groupby(['experiment'] + fam).size()
F['ahead_raw_p_lt_0_05'] = [int(raw.get(tuple(r[c] for c in ['experiment'] + fam), 0)) for r in F.to_dict('records')]
F.to_csv(os.path.join(HERE, 'advantages_families.csv'), index=False)
S = df[df.ahead_after_holm == 1].sort_values(['experiment', 'quantum_arm', 'comparator', 'p_holm_family'])
S.to_csv(os.path.join(HERE, 'advantages_survivors.csv'), index=False)

L = ['# Part B: nominal quantum leads in stored aggregates, with family size and Holm value', '',
     'Generated by fv_advantages.py from tracked aggregate CSVs only. Rule: RUNBOOK.md section 8.', '',
     f'Contrast rows read: {len(df)} in {len(F)} families from {df.source_file.nunique()} files. '
     f'Nominally ahead: {int(df.nominally_ahead.sum())}. Ahead with raw two-sided p below 0.05: '
     f'{int(((d_ > 0) & (df.p_two_sided < ALPHA)).sum())}. Ahead after Holm inside the family: {int(df.ahead_after_holm.sum())}. '
     f'Behind after Holm: {int(df.behind_after_holm.sum())}.', '']
if NOTES:
    L += ['Files not found: ' + ', '.join(NOTES), '']
L += ['## By experiment and comparator class', '',
      '| experiment | comparator class | families | cells | nominally ahead | ahead, raw p < 0.05 | ahead after Holm | behind after Holm | interval above 0 (no p stored) |',
      '|---|---|---|---|---|---|---|---|---|']
for (e, c), x in F.groupby(['experiment', 'comparator_class'], sort=False):
    L.append(f'| {e} | {c} | {len(x)} | {x.n_cells.sum()} | {x.nominally_ahead.sum()} | {x.ahead_raw_p_lt_0_05.sum()} | '
             f'{x.ahead_after_holm.sum()} | {x.behind_after_holm.sum()} | {x.interval_above_0.sum()} |')
STRONG = ['tuned or matched classical', 'best tuned classical set']


def row_md(r):
    hs = '' if pd.isna(r.holm_stored_in_source) else f'{r.holm_stored_in_source:.4f}'
    pp = 'none' if pd.isna(r.p_two_sided) else f'{r.p_two_sided:.4f}'
    ph = 'none' if pd.isna(r.p_holm_family) else f'{r.p_holm_family:.4f}'
    iv = '' if pd.isna(r.interval_lo) else f'[{r.interval_lo:+.4f}, {r.interval_hi:+.4f}]'
    return (f'| {r.experiment} | {r.data_or_label} | {r.encoder} | {r.cell} {r.protocol} | {r.quantum_arm} | {r.comparator} | '
            f'{r.metric} | {r.n_seeds} | {r.delta_quantum_minus_comparator:+.4f} | {iv} | {pp} | {r.family_size} | {ph} | {hs} |')


HEAD = ['| experiment | data or label | encoder | cell | quantum arm | comparator | metric | seeds or draws | delta | interval | raw p | family size | Holm p | Holm stored in source |',
        '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
PLANTED = S.experiment.str.contains('planted-signal')
H = S[S.comparator_class.isin(STRONG) & ~PLANTED & (S.ahead_after_both_holm == 1)]
L += ['', '## Headline: leads on real labels against tuned, matched or best classical comparators that pass Holm in the family AND the Holm value stored in the source', '',
      f'{len(H)} rows. Planted-signal controls are excluded here and listed in the next section.', ''] + HEAD
for r in H.itertuples():
    L.append(row_md(r))
SS = S[S.comparator_class.isin(STRONG)]
SW = S[~S.comparator_class.isin(STRONG)]
L += ['', '## Leads that survive Holm inside their family, tuned, matched or best classical comparators', '',
      f'{len(SS)} rows; {int(SS.ahead_after_both_holm.sum())} of them also pass the Holm value stored in the source '
      '(often a larger registered family). Rows of the hybrid C1 experiment are planted-signal controls '
      '(a signal built from a quantum kernel is planted in the label), not clinical labels.', ''] + HEAD
for r in SS.itertuples():
    L.append(row_md(r))
L += ['', '## Leads that survive Holm inside their family, untuned comparators (counts only; rows in advantages_survivors.csv)', '',
      '| experiment | quantum arm | comparator | metric | surviving cells | family size | largest delta |', '|---|---|---|---|---|---|---|']
for (e, pr, qa, c, m), x in SW.groupby(['experiment', 'protocol', 'quantum_arm', 'comparator', 'metric'], sort=False):
    L.append(f'| {e} {pr} | {qa} | {c} | {m} | {len(x)} | {x.family_size.max()} | {x.delta_quantum_minus_comparator.max():+.4f} |')

NAMED = [
    ('MedGemma, q = 8, quantum against the RBF SVM (encoder screen)',
     df.source_file.str.contains('extract') & df.encoder.str.contains('medgemma') & (df.cell == 'q8')),
    ('Band A: unweighted quantum SVM against the unweighted linear SVM (rows with raw p below 0.05)',
     df.source_file.str.contains('rerun_v2') & (df.quantum_arm == 'qsvm_unbal') & (df.comparator == 'svm_linear_unbal')
     & (df.nominally_ahead == 1) & (df.p_two_sided < ALPHA)),
    ('Band C, PCA candidate set with CV selection (all cells)',
     df.source_file.str.contains('best_classical') & (df.protocol == 'pca/cv')),
    ('Band C, pooled candidate set with CV selection (all cells)',
     df.source_file.str.contains('best_classical') & (df.protocol == 'pooled/cv')),
    ('Small training sets (100 to 283 rows): tuned fidelity kernel against tuned RBF, AUC',
     df.source_file.str.contains('c2_contrasts|c2c_contrasts') & (df.quantum_arm == 'fid_cv') & (df.comparator == 'rbf_cv')
     & (df.metric == 'auc') & df.cell.str.contains('100|200|283|pooled')),
    ('Hybrid kernel on six finding labels at 64 to 256 qubits (rows with raw p below 0.05)',
     df.source_file.str.contains('b02_contrasts') & (df.nominally_ahead == 1) & (df.p_two_sided < ALPHA)),
    ('Hybrid kernel on Fashion-MNIST at 64 qubits (all contrasts)', df.source_file.str.contains('b01b_cells')),
    ('Supervised (PLS) reduction, fair arm: quantum and hybrid against tuned classical',
     df.source_file.str.contains('l56b_cells') & (df.protocol == 'arm fair')),
    ('Echo cohort (S9): cells with the interval above 0', df.source_file.str.contains('B_echo') & (df.interval_above_0 == 1)),
    ('Insurance on the full embedding, 36,837-row pool (S9)', df.source_file.str.contains('C_fairness')),
    ('Covertype (S9)', df.source_file.str.contains('A_covertype')),
]
N = []
L += ['', '## Named cells', '']
for title, mask in NAMED:
    x = df[mask]
    L += [f'### {title}', '', f'{len(x)} rows; ahead after Holm in the family: {int(x.ahead_after_holm.sum())}; '
          f'also passing the stored Holm: {int(x.ahead_after_both_holm.sum())}.', ''] + HEAD
    for r in x.head(40).itertuples():
        L.append(row_md(r))
    L.append('')
    N.append(x.assign(named_group=title))
pd.concat(N).to_csv(os.path.join(HERE, 'advantages_named.csv'), index=False)

L += ['', '## Leads with an interval above 0 and no stored p', '',
      '| experiment | data or label | encoder | cell | protocol | quantum arm | comparator | delta | interval | note |',
      '|---|---|---|---|---|---|---|---|---|---|']
for r in df[(df.interval_above_0 == 1) & df.p_two_sided.isna()].itertuples():
    L.append(f'| {r.experiment} | {r.data_or_label} | {r.encoder} | {r.cell} | {r.protocol} | {r.quantum_arm} | {r.comparator} | '
             f'{r.delta_quantum_minus_comparator:+.4f} | [{r.interval_lo:+.4f}, {r.interval_hi:+.4f}] | {r.note} |')

# ---- simulator speed and memory (engineering facts, no accuracy claim, no p value)
E = []
MP = '2026-11_method_mpi_scaling'
for tag in ['a100', 'h200', 'h100', 'l40s']:
    t = rd(f'{MP}/r7d_summary_{tag}.csv')
    if t is None:
        continue
    piv = t.groupby(['q', 'method']).per_pair_s.median().unstack()
    if 'tn_cutn' not in piv:
        continue
    for m in [c for c in piv.columns if c != 'tn_cutn']:
        both = piv[[m, 'tn_cutn']].dropna()
        if both.empty:
            continue
        ratio = both[m] / both['tn_cutn']
        faster = ratio > 1
        qstar = np.nan
        for q in both.index:
            if faster.loc[q:].all():
                qstar = q
                break
        qmax = both.index.max()
        row = {'source_file': f'{MP}/r7d_summary_{tag}.csv', 'gpu': tag, 'baseline_method': m,
               'crossover_q_tensor_network_faster_from': qstar, 'largest_q_both_ran': int(qmax),
               'time_ratio_baseline_over_tensor_network_at_largest_q': float(ratio.loc[qmax]),
               'largest_q_baseline_completed': int(piv[m].dropna().index.max()),
               'largest_q_tensor_network_completed': int(piv['tn_cutn'].dropna().index.max())}
        for q in [16, 20, 24, 28, 30, 128]:
            row[f'ratio_q{q}'] = float(ratio.loc[q]) if q in ratio.index else np.nan
        if 'state_bytes' in t:
            sb = t[t.method == m].state_bytes.dropna()
            row['baseline_state_bytes_at_largest_q'] = float(sb.max()) if len(sb) else np.nan
        E.append(row)
E = pd.DataFrame(E)
E.to_csv(os.path.join(HERE, 'advantages_engineering.csv'), index=False)
L += ['## Simulator speed and memory (engineering, not accuracy)', '',
      'Per-pair time of each baseline divided by the cuTensorNet tensor-network time (above 1 = tensor network faster). '
      'Source: results/2026-11_method_mpi_scaling/r7d_summary_<gpu>.csv. A state vector needs 16 x 2^q bytes per state; the '
      'tensor network ran to the largest q listed.', '',
      '| GPU | baseline | tensor network faster from q | ratio at q 20 | q 24 | q 28 | q 30 | largest q baseline | largest q tensor network |',
      '|---|---|---|---|---|---|---|---|---|']
for r in E.to_dict('records'):
    g = lambda k: 'n/a' if pd.isna(r[k]) else f'{r[k]:.3g}'
    L.append(f"| {r['gpu']} | {r['baseline_method']} | {g('crossover_q_tensor_network_faster_from')} | {g('ratio_q20')} | {g('ratio_q24')} | "
             f"{g('ratio_q28')} | {g('ratio_q30')} | {r['largest_q_baseline_completed']} | {r['largest_q_tensor_network_completed']} |")
L.append('')
open(os.path.join(HERE, 'advantages.md'), 'w').write('\n'.join(L))
print('\n'.join(L[:60]))
