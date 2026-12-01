#!/usr/bin/env python
"""write_result.py -- results/2026-11_proposition_check

Writes the section "Result" of README.md from the aggregate files of this folder (rules.csv, exact.csv,
metric.csv, summary.csv, extreme.csv). It computes nothing new; the runbook part of the README is not touched.
  python write_result.py
"""
import os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
rd = lambda n: pd.read_csv(os.path.join(HERE, n))
R, X, M, S, E = rd('rules.csv'), rd('exact.csv'), rd('metric.csv'), rd('summary.csv'), rd('extreme.csv')
REAL = ['medsiglip-448', 'rad-dino', 'vit-patch32-cls']
ENC = {'medsiglip-448': 'MedSigLIP', 'rad-dino': 'RAD-DINO', 'vit-patch32-cls': 'ViT-B/32'}
g = lambda x, n=3: ('%.' + str(n) + 'g') % x
L = []
ok = bool(R.holds.all())
L.append('**%s (`rules.csv`).** This is a check of a mathematical statement about kernel entries: it gives neither a gain nor a loss '
         'of the quantum kernel and says nothing about a classifier.' % ('All five rules hold' if ok else 'Not every rule holds: ' + ', '.join(R[~R.holds].rule)))
L += ['', '| Rule | Quantity | Value | Limit | Holds |', '|---|---|---|---|---|']
for r in R.itertuples():
    L.append('| %s | %s | %s | %s | %s |' % (r.rule, r.statement, g(r.value), g(r.limit), 'yes' if r.holds else 'no'))
L += ['', 'Reading by the runbook: the exact form and the weights 5/4 and 3/4 may be stated (R1, R2); the second-order statement may be given with a '
      'remainder of at most a constant times `eta |D|^2` on the inputs tested with `eta <= 1/2` (R3; not a worst-case bound, see the amendment of 15 Nov 2026 '
      'and part E below); the third-order term may be stated (R4, R5).', '']
sv, mp = X[X.reference == 'state_vector'], X[X.reference == 'mps']
o = M[M.base_angle == 0.0]
L.append('- **R1, exact form.** Against the tracked state-vector kernel (1 to %d qubits) the closed form differs by at most %s in a kernel entry and %s in its logarithm; '
         'against the tracked matrix-product-state kernel (2 to %s qubits) by at most %s and %s (`exact.csv`, %d configurations).'
         % (sv.q.max(), g(sv.max_abs_dK.max(), 2), g(sv.max_abs_dlnK_where_K_above_1em250.max(), 2), '{:,}'.format(int(mp.q.max())), g(mp.max_abs_dK.max(), 2), g(mp.max_abs_dlnK_where_K_above_1em250.max(), 2), len(X)))
L.append('- **R2, metric at the origin.** First qubit %s, every other qubit %s to %s, entries off the diagonal at most %s, and the form depends on the difference only to %s '
         '(1 to %d qubits, central differences with step 1e-3; `metric.csv`). At constant base angles the metric changes as the third-order term predicts '
         '(second diagonal entry `3/4 - t/2`, neighbour entries `-t/2` and `-t/4`; same file).'
         % (g(o.g_first.max(), 7), g(o.g_bulk_min.min(), 6), g(max(o.g_bulk_max.max(), o.g_second.max()), 6), g(o.max_abs_off_diagonal.max(), 2), g(o.max_abs_cross_block_plus_g.max(), 2), o.q.max()))
small, quarter = S[S.eta_max <= 0.5 + 1e-12], S[S.eta_max <= 0.25 + 1e-12]
def by(df, col):
    u = df[df.data == 'uniform'][col].max()
    r = [df[df.data == d][col].max() for d in REAL]
    return g(u), g(min(r)), g(max(r))
L.append('- **R3, second order, inputs tested.** Largest `|R| / (eta |D|^2)` with `eta <= 1/2`: %s on uniform inputs, %s to %s on the features of the paper; with `eta <= 1/4`: %s and %s to %s. '
         'Here `eta` is the largest angle of the whole sample (`summary.csv`, column `C_hat`).' % (by(small, 'C_hat') + by(quarter, 'C_hat')))
L.append('- **R4 and R5, third order.** Largest `|-ln K - Q3| / (eta^2 |D|^2)` with `eta <= 1/2`: %s on uniform inputs, %s to %s on the features of the paper; '
         'between the bandwidths 1/8 and 1/16 the quantity changes by a factor of at most %s, so the remainder after the third-order term is of fourth order.'
         % (by(small, 'C3_hat') + (g(R[R.rule == 'R5'].value.iloc[0], 4),)))
eh, eq = E[E.eta == 0.5], E[E.eta <= 0.25]
top = eh.loc[eh.best_ratio_after_local_search.idxmax()]
rest = eh[eh.q != top.q].best_ratio_after_local_search
L.append('- **Part E, search for the worst case (descriptive, no rule).** With `eta` the largest angle of the pair: for `eta` = 1/4, 1/8 and 1/16 the largest ratio found is %s, %s and %s '
         '(2 to 16 qubits), against the proven constant 5 for `eta <= 1/4`, which is not optimised. For `eta` = 1/2 the search found %s at %d qubits%s and %s to %s at the other qubit counts: '
         'at `eta` = 1/2 no constant near 1 holds in the worst case, as the amendment states, and the proof does not cover it (single transfer factors can become small there). '
         'These are lower bounds found by a search (`extreme.csv`).'
         % (g(E[E.eta == 0.25].best_ratio_after_local_search.max()), g(E[E.eta == 0.125].best_ratio_after_local_search.max()), g(E[E.eta == 0.0625].best_ratio_after_local_search.max()),
            g(top.best_ratio_after_local_search), int(top.q), ' (a pair with alternating signs)' if bool(top.best_pair_is_alternating_sign) else '', g(rest.min()), g(rest.max())))
L += ['', 'Sizes under the bandwidth rule of the paper, `beta = 1/sqrt(q/16)` (`summary.csv`; descriptive, no threshold). Relative error = `|R| / Q`, the error of the exponent; '
      '`K` against the Gaussian with the weights 5/4 and 3/4. Uniform inputs: 12,720 pairs per seed, 5 seeds; features of the paper: training rows, 79,800 pairs per seed, 5 seeds, '
      'the largest value over the three encoders (full dimension: 1,152 for MedSigLIP, 768 for the two others).', '',
      '| q | beta | Uniform: mean relative error | Uniform: largest | Features: mean relative error | Features: largest | Features: mean abs difference of K | Features: largest | Gaussian coefficient over the default RBF coefficient |',
      '|---|---|---|---|---|---|---|---|---|']
rule = S[S.beta_name == '1/sqrt(q/16)']
for lab in ['16', '32', '64', '128', '256', '512', 'full']:
    if lab == 'full':
        rr = pd.concat([rule[(rule.data == d) & (rule.q == rule[rule.data == d].q.max())] for d in REAL]); uu = rule[(rule.data == 'uniform') & (rule.q == 1152)]; qn = 'full (uniform: 1,152)'
    else:
        rr = rule[rule.data.isin(REAL) & (rule.q == int(lab))]; uu = rule[(rule.data == 'uniform') & (rule.q == int(lab))]; qn = lab
    assert len(rr) == 3 and len(uu) == 1
    L.append('| %s | %s | %s | %s | %s | %s | %s | %s | %s to %s |' % (qn, g(uu.beta.iloc[0]) if lab != 'full' else '0.118 or 0.144', g(uu.mean_rel_R.iloc[0], 2), g(uu.max_rel_R.iloc[0], 2), g(rr.mean_rel_R.max(), 2), g(rr.max_rel_R.max(), 2),
                                                               g(rr.mean_abs_dK_weighted.max(), 2), g(rr.max_abs_dK_weighted.max(), 2), g(rr.gamma_gaussian_over_gamma_scale_mean.min(), 3), g(rr.gamma_gaussian_over_gamma_scale_mean.max(), 3)))
allr = rule[rule.data.isin(REAL)]
L += ['', 'Under the rule the Gaussian form has the kernel coefficient `3/4 beta^2 = 12/q`; on the features of the paper this is %s to %s times the default coefficient `1 / (q Var(F))` of the RBF kernel of the paper. '
      'From 64 qubits on the relative error of the exponent is at most %s on average and %s in a single pair on the features of the paper; at 16 qubits, where the rule gives `beta = 1` and angles reach 1, it is %s on average and up to %s, '
      'so the form does not describe the 16-qubit kernel of the re-examined study.' % (
          g(allr.gamma_gaussian_over_gamma_scale_mean.min(), 3), g(allr.gamma_gaussian_over_gamma_scale_mean.max(), 3), g(allr[allr.q >= 64].mean_rel_R.max(), 2), g(allr[allr.q >= 64].max_rel_R.max(), 2),
          g(allr[allr.q == 16].mean_rel_R.max(), 2), g(allr[allr.q == 16].max_rel_R.max(), 2)),
      '', 'What this does not show: anything about classifiers (close kernel entries do not imply equal fitted models); the circuits with two or three repetitions; the other feature maps; `beta = 1` at up to 16 qubits; '
      'a worst-case constant for `eta` above 1/4. The proven statement (constant 5 for `eta <= 1/4`) is nearly empty at the sizes of the paper: under the rule it applies from 256 qubits and bounds the relative error by `26.7 / sqrt(q)`, '
      'far above the measured values of the table.',
      '', 'Run: job 29184075 (`PRC_propcheck`, 8 CPUs, 52 minutes 35 seconds, commit `a5ba6865`); smoke runs 29183569 and 29183797 after the amendments. Most of the time went to part D (reading the embeddings, 39 minutes) and part E (8 minutes). '
      'Files: `exact.csv`, `metric.csv`, `synthetic.csv`, `real.csv`, `summary.csv`, `rules.csv`, `extreme.csv`; code `prop_check.py`, `prop_check.sbatch`, `write_result.py`; `REPRODUCE.md`; `checksums.md5`. '
      'The per-unit files of the resumable run (`_parts/`) are not committed; `synthetic.csv` and `real.csv` hold their rows. Aggregates over pairs only: no feature, kernel entry, label or identifier of a row is in this folder.']
p = os.path.join(HERE, 'README.md')
s = open(p, encoding='utf-8').read()
head = s[:s.index('## Result')]
out = head + '## Result (production run of 15 Nov 2026)\n\nAdded after the production run; the runbook and the amendments above are not edited. Written by `write_result.py` from the files of this folder.\n\n' + '\n'.join(L) + '\n'
assert chr(0x2014) not in out
open(p, 'w', encoding='utf-8').write(out)
print('\n'.join(L)[:6000])
