#!/usr/bin/env python
"""
aggregate_ext.py: results/2026-11_scale_v3_seeds10to19 (scale v3 extended to seeds 10 to 19, post hoc).

The statistics are computed by the stored aggregator, results/2026-11_scale_v3/aggregate.py, which is
imported from its file (not copied, not edited) and run on three sets of part files:

  A  seeds 0 to 9    stored parts            control only: must reproduce the stored CSV files byte for byte
  B  seeds 10 to 19  new parts
  C  seeds 0 to 19   stored and new parts    post hoc pooled reading

Two values of the stored module are set per reading: the seed list and the expected row count.  One
function is extended: the exact sign-flip p value (sensitivity only, used for no verdict) returns no
value above 16 seeds in the stored code; for more seeds the same exact two-sided value is computed over
all 2^n sign assignments from the sums of two halves.  For 16 seeds or fewer the stored function is used.

This script then copies the tables of B and C into this folder (suffix _s10to19, _s0to19) and writes
verdicts_side_by_side.csv, counts_side_by_side.csv, controls.txt, README.md and paper_sentence.md.
Reading A is taken from the stored folder as reported.

  python results/2026-11_scale_v3_seeds10to19/aggregate_ext.py [--new-parts DIR] [--work DIR] [--out DIR]

Reads per-seed aggregate rows only.
"""
import argparse
import contextlib
import glob
import hashlib
import importlib.util
import io
import os
import shutil
import sys

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True     # importing the stored aggregate.py must not leave a __pycache__ in the stored folder
HERE = os.path.dirname(os.path.abspath(__file__))
STORED = os.path.join(os.path.dirname(HERE), '2026-11_scale_v3')
STORED_PARTS = '/orcd/pool/005/sebasmos/qsc3_scale_v3/parts'
NEW_PARTS = '/orcd/pool/005/sebasmos/qsc3_scale_v3_s10to19/parts'
WORK = '/orcd/pool/005/sebasmos/qsc3_scale_v3_s10to19/agg'
AGG_MD5 = '26cd954e95861192e87ea60a0b74f0da'      # aggregate.py in the stored checksums.md5
TABLES = ['scale_summary', 'threshold', 'paired_tests', 'pooled_tests', 'tuning_summary', 'prep_shift']
CONTROL_FILES = ['scale_all.csv', 'scale_summary.csv', 'threshold.csv', 'paired_tests.csv', 'pooled_tests.csv',
                 'tuning_summary.csv', 'prep_shift.csv', 'v2_check.csv', 'summary.md']
C2 = 'C2_primary_Qcv_rule_minus_RBFcv'
C3 = 'C3_Qcv_beta1_minus_RBFcv'
S1, S2, S3 = 'S1_QC1_rule_minus_RBFcv', 'S2_QC1_rule_minus_RBFC1', 'S3_Qsel_minus_RBFwide'
S4, S5 = 'S4_Qcv_rule_minus_LINcv', 'S5_QC1_beta1_minus_RBFcv'
PRIMARY, OTHER = 'train_only', 'transductive'
KEYS = ['A', 'B', 'C']
LABEL = {'A': 'seeds 0 to 9 (stored)', 'B': 'seeds 10 to 19', 'C': 'seeds 0 to 19 (post hoc)'}
SEEDS = {'A': list(range(10)), 'B': list(range(10, 20)), 'C': list(range(20))}
SUFFIX = {'B': '_s10to19', 'C': '_s0to19'}


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load_stored_aggregator():
    path = os.path.join(STORED, 'aggregate.py')
    got = md5(path)
    if got != AGG_MD5:
        sys.exit(f'stored aggregate.py has md5 {got}, expected {AGG_MD5}: stop')
    spec = importlib.util.spec_from_file_location('stored_aggregate', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


agg = load_stored_aggregator()
MODELS, Q_ORDER, ENC, MARGIN = agg.MODELS, agg.Q_ORDER, agg.ENC, agg.MARGIN
_stored_signflip = agg.signflip_p


def _half_sums(x):
    signs = ((np.arange(2 ** len(x))[:, None] >> np.arange(len(x))) & 1) * 2 - 1
    return (signs * x).sum(axis=1)


def signflip_split(d):
    """Exact two-sided sign-flip p value of the mean over all 2^n assignments, from the sums of two halves."""
    d = np.asarray(d, dtype=float)
    n = len(d)
    means = np.abs(np.add.outer(_half_sums(d[:n // 2]), _half_sums(d[n // 2:]))) / n
    return float((means >= abs(d.mean()) - 1e-12).mean())


def signflip_ext(d):
    d = np.asarray(d, dtype=float)
    if len(d) <= 16:
        return _stored_signflip(d)
    if len(d) > 26:
        return np.nan
    return signflip_split(d)


def selfcheck_signflip():
    """The split enumeration must give the value of the stored function where both are defined."""
    rs = np.random.RandomState(0)
    worst = 0.0
    for n in (3, 7, 10, 12, 15, 16):
        for _ in range(5):
            x = rs.normal(0.3 * rs.rand(), 1.0, size=n)
            worst = max(worst, abs(signflip_split(x) - _stored_signflip(x)))
    x = np.round(rs.normal(-0.01, 0.02, size=10), 2)                 # ties between assignments
    worst = max(worst, abs(signflip_split(x) - _stored_signflip(x)))
    return worst


def run_stored_main(parts_dir, out_dir, seeds):
    """Run the stored aggregate.main() on one set of part files, with the seed list of the reading."""
    os.makedirs(out_dir, exist_ok=True)
    agg.SEEDS = list(seeds)
    agg.EXPECTED_ROWS = len(agg.PREPS) * len(agg.MODELS) * len(agg.Q_ORDER) * len(seeds) * len(agg.BETAS)
    agg.signflip_p = signflip_ext
    argv = sys.argv
    sys.argv = ['aggregate.py', '--parts', parts_dir, '--out', out_dir]
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            agg.main()
    finally:
        sys.argv = argv
    with open(os.path.join(out_dir, 'stdout.txt'), 'w') as fh:
        fh.write(buf.getvalue())


def link_parts(dst, sources):
    if os.path.isdir(dst):
        shutil.rmtree(dst)
    os.makedirs(dst)
    n = 0
    for src in sources:
        for p in sorted(glob.glob(os.path.join(src, '*.csv'))):
            os.symlink(p, os.path.join(dst, os.path.basename(p)))
            n += 1
    return n


def read_csv(path):
    head = pd.read_csv(path, nrows=0).columns
    want = {c: str for c in ['q_label', 'q_lo_last_share_le_0.5', 'q_hi_first_share_gt_0.5'] if c in head}
    return pd.read_csv(path, dtype=want)


def read_tables(folder, suffix=''):
    return {name: read_csv(os.path.join(folder, f'{name}{suffix}.csv')) for name in TABLES}


# ----------------------------------------------------------------------------- facts per reading
def v4(v):
    v = str(v)
    return 'PARITY' if v.startswith('PARITY') else v


def cnt(t):
    v = t.verdict.astype(str)
    return (int(v.str.startswith('PARITY').sum()), int((v == 'QUANTUM LOWER').sum()),
            int((v == 'QUANTUM HIGHER').sum()), int((v == 'NOT SHOWN').sum()))


def cs(c):
    return ' / '.join(str(x) for x in c)


def sel(tests, contrast, metric='f1', prep=PRIMARY, model=None):
    t = tests[(tests.contrast == contrast) & (tests.metric == metric) & (tests.prep == prep)]
    return t if model is None else t[t.model == model]


def word(a, b):
    a, b = v4(a), v4(b)
    if a == b:
        return 'repeated'
    return 'not repeated' if 'NOT SHOWN' in (a, b) else 'contradicted'


def cell(r):
    return f'{ENC[r.model]} q = {r.q_label}'


def cells(t):
    return '; '.join(cell(r) for _, r in t.iterrows()) if len(t) else 'none'


def qs_by_enc(t):
    """'MedSigLIP q = 24, 28; RAD-DINO q = 512' for the rows of t."""
    out = []
    for m in MODELS:
        tm = t[t.model == m]
        if len(tm):
            out.append(f'{ENC[m]} q = ' + ', '.join(tm.q_label))
    return '; '.join(out) if out else 'none'


def facts(R):
    """Every number used in README.md and paper_sentence.md for one reading, from its tables."""
    T, thr, tun, shift, ps = R['paired_tests'], R['threshold'], R['tuning_summary'], R['prep_shift'], R['ps']
    f = {'n': int(sel(T, C2).n_seeds.max())}
    c2 = sel(T, C2).reset_index(drop=True)
    f['c2'] = c2
    f['counts'] = cnt(c2)
    f['enc'] = {m: cnt(c2[c2.model == m]) for m in MODELS}
    f['n_neg'] = int((c2.mean_diff < 0).sum())
    f['mean33'] = float(c2.mean_diff.mean())
    f['lo'], f['hi'] = c2.loc[c2.mean_diff.idxmin()], c2.loc[c2.mean_diff.idxmax()]
    f['failed'] = c2[c2.n_degenerate_quantum > c2.n_seeds / 2]
    f['small'] = c2[c2.verdict.astype(str).str.contains('small difference')]
    f['low'] = c2[c2.verdict == 'QUANTUM LOWER']
    f['high'] = c2[c2.verdict == 'QUANTUM HIGHER']
    # AUC line
    auc = sel(T, C2, 'auc').reset_index(drop=True)
    f['auc'], f['auc_counts'] = auc, cnt(auc)
    f['auc_enc'] = {m: cnt(auc[auc.model == m]) for m in MODELS}
    f['auc_tr_counts'] = cnt(sel(T, C2, 'auc', OTHER))
    f['auc_not_tie'] = auc[~auc.verdict.astype(str).str.startswith('PARITY')]
    k = auc.set_index(['model', 'q_label']).mean_diff
    f['auc_in_low'] = [(cell(r), float(k[(r.model, r.q_label)])) for _, r in f['low'].iterrows()]
    # jointly tuned
    s3 = sel(T, S3).reset_index(drop=True)
    f['s3'], f['s3_counts'] = s3, cnt(s3)
    f['s3_enc'] = {m: cnt(s3[s3.model == m]) for m in MODELS}
    tp = tun[tun.prep == PRIMARY]
    f['beta_quarter_cells'] = int((tp.qsel_beta_mode.astype(str) == '1/4').sum())
    f['beta_modes'] = dict(tp.qsel_beta_mode.astype(str).value_counts())
    # sign-flip sensitivity: Holm over the 11 q of an encoder on the exact sign-flip p value
    sf = []
    for m in MODELS:
        t = c2[c2.model == m]
        sf.append(pd.DataFrame({'model': m, 'q_label': t.q_label.values, 'p_signflip_holm': agg.holm(t.p_signflip.values)}))
    sf = pd.concat(sf, ignore_index=True)
    d = ps[ps.prep == PRIMARY].assign(d=lambda x: x.q_cv_rule_f1 - x.rbfcv_f1)
    nlow = d.groupby(['model', 'q_label']).d.apply(lambda x: int((x < 0).sum())).rename('n_seeds_lower').reset_index()
    c2s = c2.merge(sf, on=['model', 'q_label']).merge(nlow, on=['model', 'q_label'])
    f['c2s'] = c2s
    f['sf_low_kept'] = c2s[(c2s.verdict == 'QUANTUM LOWER') & (c2s.p_signflip_holm < 0.05)]
    f['sf_low_lost'] = c2s[(c2s.verdict == 'QUANTUM LOWER') & ~(c2s.p_signflip_holm < 0.05)]
    f['sf_extra'] = c2s[~c2s.verdict.isin(['QUANTUM LOWER', 'QUANTUM HIGHER']) & (c2s.p_signflip_holm < 0.05)]
    # without the rule
    c3 = sel(T, C3).reset_index(drop=True)
    low3 = c3.verdict == 'QUANTUM LOWER'
    fail3 = (~low3) & (c3.n_degenerate_quantum > c3.n_seeds / 2)
    v = c3.verdict.astype(str)
    f['c3'], f['c3_counts'] = c3, cnt(c3)
    f['c3_low_enc'] = {m: int((low3 & (c3.model == m)).sum()) for m in MODELS}
    f['c3_failed'] = c3[fail3]
    f['c3_split'] = (int(low3.sum()), int(fail3.sum()), int((v.str.startswith('PARITY') & ~fail3).sum()),
                     int(((v == 'QUANTUM HIGHER') & ~fail3).sum()), int(((v == 'NOT SHOWN') & ~fail3).sum()))
    # threshold
    f['thr'] = {(r.prep, r.model): (r['q_lo_last_share_le_0.5'], r['q_hi_first_share_gt_0.5'], r.seeds_per_bracket)
                for _, r in thr.iterrows()}
    # preprocessing arms
    tr = sel(T, C2, 'f1', OTHER).reset_index(drop=True)
    f['tr'], f['tr_counts'] = tr, cnt(tr)
    a = c2.set_index(['model', 'q_label']).verdict.map(v4)
    b = tr.set_index(['model', 'q_label']).verdict.map(v4).reindex(a.index)
    f['arm_diff'] = [(m, q, a[(m, q)], b[(m, q)]) for (m, q) in a.index if a[(m, q)] != b[(m, q)]]
    col = 'q_cv_rule_f1__diff_mean'
    big = shift.loc[shift[col].abs().idxmax()]
    f['shift_big'] = (float(big[col]), big.model, big.q_label)
    f['outside_max'] = float(shift.test_frac_outside_unit_mean.max())
    # secondary contrasts
    f['sec'] = {(c, p): cnt(sel(T, c, 'f1', p)) for c in (S1, S2, S3, S4, S5, C3, C2) for p in (PRIMARY, OTHER)}
    f['sec_enc'] = {(c, m): cnt(sel(T, c, 'f1', PRIMARY, m)) for c in (S1, S2, S3, S4, S5, C3, C2) for m in MODELS}
    f['n_higher_any'] = int((T.verdict == 'QUANTUM HIGHER').sum())
    f['higher_any'] = T[T.verdict == 'QUANTUM HIGHER']
    # tuning
    f['edge_cells'] = (int(tun.rbfcv_edge_flag.astype(str).str.lower().eq('true').sum()), len(tun))
    g = pd.to_numeric(ps.rbfcv_gamma, errors='coerce') == 0.01
    share = g.groupby([ps.prep, ps.model, ps.q_label]).mean()
    f['gamma_cells'] = (int((share > 0.5).sum()), len(share))
    f['gamma_share'] = float(g.mean())
    f['wide_share'] = float((ps.rbfwide_gamma_mult.astype(float) == 0.01).mean())
    # q = 512, primary arm
    f['q512'] = c2s[c2s.q_label == '512']
    f['pooled'] = R['pooled_tests']
    f['rows'] = R['rows']
    return f


def reading_enc(t, seedword):
    """The four cases of the stored runbook for one encoder, with the seed count of the reading."""
    v = t.verdict.astype(str)
    par, low = t[v.str.startswith('PARITY')], t[v == 'QUANTUM LOWER']
    high, ns = t[v == 'QUANTUM HIGHER'], t[v == 'NOT SHOWN']
    oc = t[t.n_degenerate_quantum > t.n_seeds / 2]
    ql = lambda x: ', '.join(x.q_label) if len(x) else 'none'    # noqa: E731
    rng = (f'Mean difference from {t.mean_diff.min():+.3f} (q = {t.loc[t.mean_diff.idxmin()].q_label}) to '
           f'{t.mean_diff.max():+.3f} (q = {t.loc[t.mean_diff.idxmax()].q_label}); the 90 percent intervals over all q '
           f'lie within [{t.ci90_lo.min():+.3f}, {t.ci90_hi.max():+.3f}].')
    if len(low):
        head = (f'QUANTUM LOWER at q = {ql(low)}. Reading: the rule does not keep parity there, and "parity up to the '
                f'full embedding dimension" is not supported for this encoder. PARITY at q = {ql(par)}; NOT SHOWN at '
                f'q = {ql(ns)}; QUANTUM HIGHER at q = {ql(high)}.')
    elif len(par) == len(t):
        head = (f'PARITY at all {len(t)} q. Reading: with the rule the quantum kernel SVM is equivalent to the tuned RBF '
                f'SVM within {MARGIN} F1 from 20 qubits to the full embedding dimension. A tie, no advantage.')
    elif len(high):
        head = (f'QUANTUM HIGHER at q = {ql(high)}. Reading: an observed difference on one dataset at {seedword}, not '
                f'called an advantage. PARITY at q = {ql(par)}; NOT SHOWN at q = {ql(ns)}; no QUANTUM LOWER.')
    else:
        head = (f'PARITY at q = {ql(par)}; NOT SHOWN at q = {ql(ns)}; no QUANTUM LOWER. Reading: the rule keeps the '
                f'quantum kernel inside the reported intervals of tuned RBF, equivalence is shown only at the listed q, '
                f'the rest are not settled at {seedword}. Not "parity at every q".')
    if len(oc):
        head += f' One-class predictions in more than half the seeds at q = {ql(oc)}: those cells count as failed.'
    return head + ' ' + rng


def side_by_side(R):
    """One row per contrast, metric, arm, encoder and q with the three readings and the comparison words."""
    key = ['contrast', 'role', 'metric', 'prep', 'model', 'q_label']
    cols = ['n_seeds', 'mean_quantum', 'mean_classical', 'mean_diff', 'ci90_lo', 'ci90_hi', 'ci95_lo', 'ci95_hi',
            'p_tost_holm', 'p_ttest_holm', 'p_signflip', 'n_degenerate_quantum', 'verdict']
    out = None
    for k in KEYS:
        t = R[k]['paired_tests'][key + cols].rename(columns={c: f'{c}_{k}' for c in cols})
        out = t if out is None else out.merge(t, on=key, how='left', sort=False)     # keeps the order of the stored table
    out['A_to_B'] = [word(a, b) for a, b in zip(out.verdict_A, out.verdict_B)]
    out['A_to_C'] = [word(a, b) for a, b in zip(out.verdict_A, out.verdict_C)]
    return out


def count_table(R):
    rows = []
    first = R['A']['paired_tests']
    for (c, role, metric, prep), _ in first.groupby(['contrast', 'role', 'metric', 'prep'], sort=False):
        for m in MODELS + ['all']:
            row = {'contrast': c, 'role': role, 'metric': metric, 'prep': prep, 'encoder': m}
            for k in KEYS:
                t = sel(R[k]['paired_tests'], c, metric, prep, None if m == 'all' else m)
                p, lo, hi, ns = cnt(t)
                row.update({f'tie_{k}': p, f'lower_{k}': lo, f'higher_{k}': hi, f'not_settled_{k}': ns,
                            f'one_class_in_more_than_half_the_seeds_{k}': int((t.n_degenerate_quantum > t.n_seeds / 2).sum()),
                            f'cells_{k}': len(t)})
            rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- texts
def three(F, fn):
    return ' | '.join(str(fn(F[k])) for k in KEYS)


def thr_text(f, prep=PRIMARY):
    return '; '.join(f'{ENC[m]} ({f["thr"][(prep, m)][0]}, {f["thr"][(prep, m)][1]}]' for m in MODELS)


def transitions(sbs, metric='f1', prep=PRIMARY, contrast=C2):
    t = sbs[(sbs.contrast == contrast) & (sbs.metric == metric) & (sbs.prep == prep)].copy()
    for k in KEYS:
        t[f'v_{k}'] = t[f'verdict_{k}'].map(v4)
    return t


def trans_sentence(t, to):
    """From the stored verdict to reading `to`: where the cells not settled and the settled cells end."""
    a_ns = t[t.v_A == 'NOT SHOWN']
    a_set = t[t.v_A != 'NOT SHOWN']
    vc = a_ns[f'v_{to}'].value_counts()
    keep = int((a_set.v_A == a_set[f'v_{to}']).sum())
    lost = int((a_set[f'v_{to}'] == 'NOT SHOWN').sum())
    flip = len(a_set) - keep - lost
    return (f'of the {len(a_ns)} cells not settled at seeds 0 to 9, {int(vc.get("PARITY", 0))} read tie, '
            f'{int(vc.get("QUANTUM LOWER", 0))} quantum lower, {int(vc.get("QUANTUM HIGHER", 0))} quantum higher and '
            f'{int(vc.get("NOT SHOWN", 0))} stay not settled; of the {len(a_set)} cells settled at seeds 0 to 9, {keep} keep '
            f'their verdict, {lost} read not settled and {flip} read a different settled verdict')


def changed_rows(t):
    rows = []
    for _, r in t.iterrows():
        if not (r.v_A == r.v_B == r.v_C):
            rows.append(f'| {ENC[r.model]} | {r.q_label} | {r.v_A} ({r.mean_diff_A:+.3f}) | {r.v_B} ({r.mean_diff_B:+.3f}) | '
                        f'{r.v_C} ({r.mean_diff_C:+.3f}) | {r.A_to_B} | {r.A_to_C} |')
    return rows


def limitation_sentence(F):
    nB, nC = F['B']['counts'][3], F['C']['counts'][3]
    if nC < 17:
        tail = f'with all 20 available seeds (post hoc) {nC} of 33 cells remain not settled'
    else:
        tail = 'doubling the seeds does not reduce the number of cells not settled'
    return (f'Cells not settled: 17 of 33 at seeds 0 to 9 (stored), {nB} of 33 at seeds 10 to 19, {nC} of 33 with all 20 '
            f'seeds (post hoc); {tail}.')


def verdict_block(F, sbs):
    L = ['## Verdict in plain words (primary arm, read against the runbook rule)', '',
         'Three readings side by side. A is the stored result and stays as reported. B is new and uses the same',
         'number of seeds. C pools A and B and is post hoc: the 20-seed test is a second look that was not planned',
         'and is not adjusted for the first one. Counts are tie / quantum lower / quantum higher / not settled.', '',
         '| contrast | A: seeds 0 to 9 (stored) | B: seeds 10 to 19 | C: seeds 0 to 19 (post hoc) |', '|---|---|---|---|',
         f'| **primary: with the rule against tuned RBF, test F1, 33 cells** | {three(F, lambda f: cs(f["counts"]))} |']
    for m in MODELS:
        L.append(f'| primary, {ENC[m]}, 11 cells | {three(F, lambda f: cs(f["enc"][m]))} |')
    L += [f'| primary: cells with mean difference below zero | {three(F, lambda f: str(f["n_neg"]) + " of 33")} |',
          f'| primary: mean of the 33 cell differences (F1) | {three(F, lambda f: format(f["mean33"], "+.4f"))} |',
          f'| primary: cells failed by the one-class clause | {three(F, lambda f: len(f["failed"]))} |',
          f'| same contrast on test AUC, 33 cells | {three(F, lambda f: cs(f["auc_counts"]))} |',
          f'| jointly tuned (secondary), test F1 | {three(F, lambda f: cs(f["s3_counts"]))} |',
          f'| without the rule (beta = 1), by the F1 verdict alone | {three(F, lambda f: cs(f["c3_counts"]))} |',
          f'| without the rule: lower / failed in addition / tie / higher / not settled | {three(F, lambda f: cs(f["c3_split"]))} |',
          f'| transductive arm, primary contrast | {three(F, lambda f: cs(f["tr_counts"]))} |',
          f'| cells whose verdict differs between the two preprocessing arms | {three(F, lambda f: str(len(f["arm_diff"])) + " of 33")} |',
          f'| concentration bracket, primary arm | {three(F, thr_text)} |', '']
    t = transitions(sbs)
    b, c = F['B'], F['C']

    def gain(f):
        h = f['counts'][2]
        return '**does not gain in any cell**' if h == 0 else f'is higher in {h} cells (an observed difference, not called an advantage)'
    L.append(f'- **With the bandwidth rule, quantum kernel SVM against the tuned RBF SVM, 33 cells (3 encoders x 11 q).** '
             f'Seeds 10 to 19: the quantum kernel {gain(b)}. It ties (equivalent within {MARGIN} F1) in {b["counts"][0]} cells, '
             f'is lower in {b["counts"][1]} cells and {b["counts"][3]} cells are not settled at 10 seeds; the mean difference is below '
             f'zero in {b["n_neg"]} of 33 cells. All 20 seeds (post hoc): the quantum kernel {gain(c)}. It ties in {c["counts"][0]} cells, '
             f'is lower in {c["counts"][1]} cells and {c["counts"][3]} cells are not settled at 20 seeds; the mean difference is below zero '
             f'in {c["n_neg"]} of 33 cells. Stored (seeds 0 to 9): tie 12, lower 4, higher 0, not settled 17, below zero in 31 of 33.')
    for m in MODELS:
        parts = []
        for k in ('B', 'C'):
            tt = F[k]['c2'][F[k]['c2'].model == m]
            p_, l_, h_, n_ = cnt(tt)
            w = tt.loc[tt.mean_diff.idxmin()]
            parts.append(f'{LABEL[k].capitalize()}: tie {p_}, loss {l_}, gain {h_}, not settled {n_}; lowest mean difference {w.mean_diff:+.3f} at '
                         f'q = {w.q_label}, 90 percent interval [{w.ci90_lo:+.3f}, {w.ci90_hi:+.3f}], verdict {w.verdict}')
        p_, l_, h_, n_ = F['A']['enc'][m]
        L.append(f'  - {ENC[m]}. ' + '. '.join(parts) + f'. Stored: tie {p_}, loss {l_}, gain {h_}, not settled {n_}.')
    wb, wc = t.A_to_B.value_counts(), t.A_to_C.value_counts()
    L.append(f'- **Stored verdicts against the new readings (words fixed in the runbook).** Against seeds 10 to 19: repeated in '
             f'{int(wb.get("repeated", 0))} of 33 cells, not repeated in {int(wb.get("not repeated", 0))}, contradicted in '
             f'{int(wb.get("contradicted", 0))}' + (f' ({cells(t[t.A_to_B == "contradicted"])})' if wb.get('contradicted', 0) else '')
             + f'. Against all 20 seeds: repeated in {int(wc.get("repeated", 0))}, not repeated in {int(wc.get("not repeated", 0))}, '
             f'contradicted in {int(wc.get("contradicted", 0))}'
             + (f' ({cells(t[t.A_to_C == "contradicted"])})' if wc.get('contradicted', 0) else '')
             + f'. Seeds 10 to 19: {trans_sentence(t, "B")}. All 20 seeds: {trans_sentence(t, "C")}. The cells are listed in the next section.')
    L.append(f'- **Limitation, by the wording fixed in the runbook.** {limitation_sentence(F)}')
    for k in ('B', 'C'):
        f = F[k]
        if len(f['small']):
            L.append(f'- **{LABEL[k].capitalize()}: cells labelled "PARITY (small difference)" by the stored code** (both tests pass; counted as a tie '
                     f'and listed here): ' + '; '.join(f'{cell(r)} ({r.mean_diff:+.3f}, {r.verdict})' for _, r in f['small'].iterrows()) + '.')
        if len(f['failed']):
            L.append(f'- **{LABEL[k].capitalize()}: cells failed by the one-class clause** (quantum arm one-class in more than half the seeds, reported '
                     f'as failed whatever the F1 verdict): {cells(f["failed"])}.')

    def auc_line(f):
        s = (f'tie in {f["auc_counts"][0]} of 33 cells on the primary arm (' + ', '.join(f'{ENC[m].split(" ")[0]} {f["auc_enc"][m][0]}' for m in MODELS)
             + f') and in {f["auc_tr_counts"][0]} of 33 on the transductive arm; lower in {f["auc_counts"][1]}, higher in {f["auc_counts"][2]}, '
             f'not settled in {f["auc_counts"][3]}')
        if len(f['auc_not_tie']):
            s += ' (not a tie: ' + '; '.join(f'{cell(r)} {v4(r.verdict)}' for _, r in f['auc_not_tie'].iterrows()) + ')'
        if f['auc_in_low']:
            s += '; AUC difference in the cells with lower F1: ' + ', '.join(f'{c_} {d_:+.3f}' for c_, d_ in f['auc_in_low'])
        return s
    L.append('- **AUC, same contrast (the runbook reads F1 next to AUC).** ' + ' '.join(f'{LABEL[k].capitalize()}: {auc_line(F[k])}.' for k in ('B', 'C', 'A')))

    def s3_line(f):
        s3 = f['s3']
        low = s3[s3.verdict == 'QUANTUM LOWER']
        high = s3[s3.verdict == 'QUANTUM HIGHER']
        s = (f'tie in {f["s3_counts"][0]} of 33 cells (' + ', '.join(f'{ENC[m].split(" ")[0]} {f["s3_enc"][m][0]}' for m in MODELS)
             + f'), lower in {f["s3_counts"][1]}' + (' (' + '; '.join(f'{cell(r)} {r.mean_diff:+.3f}' for _, r in low.iterrows()) + ')' if len(low) else '')
             + f', higher in {f["s3_counts"][2]}' + (' (' + '; '.join(f'{cell(r)} {r.mean_diff:+.3f}' for _, r in high.iterrows()) + ')' if len(high) else '')
             + f', not settled in {f["s3_counts"][3]}; inner CV picks beta = 1/4, the smallest value of its grid, as the most frequent '
             f'choice in {f["beta_quarter_cells"]} of 33 cells')
        return s
    L.append('- **Jointly tuned, secondary (contrast `S3_Qsel_minus_RBFwide`, test F1, primary arm: bandwidth factor and C both chosen '
             'by inner CV, RBF with the wider bandwidth grid).** ' + ' '.join(f'{LABEL[k].capitalize()}: {s3_line(F[k])}.' for k in ('B', 'C', 'A')))

    def sf_line(f):
        nl = len(f['low'])
        s = (f'of the {nl} cells read QUANTUM LOWER by the t test, the exact sign-flip test with Holm keeps {len(f["sf_low_kept"])} '
             f'below 0.05')
        if nl:
            s += ' (' + '; '.join(f'{cell(r)} {r.p_signflip_holm:.3f}' for _, r in pd.concat([f['sf_low_kept'], f['sf_low_lost']]).sort_index().iterrows()) + ')'
        if len(f['high']):
            hh = f['c2s'][f['c2s'].verdict == 'QUANTUM HIGHER']
            s += '; cells read QUANTUM HIGHER by the t test: ' + '; '.join(f'{cell(r)} sign-flip Holm {r.p_signflip_holm:.3f}' for _, r in hh.iterrows())
        if len(f['sf_extra']):
            s += ('; below 0.05 under the sign-flip test but not called lower or higher by the rule: '
                  + '; '.join(f'{cell(r)} (sign-flip Holm {r.p_signflip_holm:.3f}, mean difference {r.mean_diff:+.3f}, lower in {r.n_seeds_lower} of '
                              f'{r.n_seeds} seeds, rule verdict {r.verdict})' for _, r in f['sf_extra'].iterrows()))
        else:
            s += '; no other cell is below 0.05 under the sign-flip test'
        return s
    L.append('- **Sensitivity to the test (exact sign-flip p value, Holm over the 11 q of an encoder; not used for any verdict).** '
             + ' '.join(f'{LABEL[k].capitalize()}: {sf_line(F[k])}.' for k in ('B', 'C', 'A')) + ' The rule verdicts are kept as fixed.')

    def c3_line(f):
        lo, fa, ti, hi, ns = f['c3_split']
        return (f'lower or failed in {lo + fa} of 33 cells: lower by the test in {lo} (' + ', '.join(f'{ENC[m].split(" ")[0]} {f["c3_low_enc"][m]}' for m in MODELS)
                + f') and failed by the one-class clause in {fa} more' + (f' ({qs_by_enc(f["c3_failed"])})' if fa else '')
                + f'; tie in {ti}, higher in {hi}, not settled in {ns}')
    L.append('- **Without the rule (beta = 1).** ' + ' '.join(f'{LABEL[k].capitalize()}: {c3_line(F[k])}.' for k in ('B', 'C', 'A'))
             + ' The kernel concentrates and the classifier predicts one class at large q (Result 3).')
    L.append('- **Concentration threshold (beta = 1), bracket (q_lo, q_hi] on the primary arm.** '
             + ' '.join(f'{LABEL[k].capitalize()}: {thr_text(F[k])}.' for k in ('B', 'C', 'A')))

    def arm_line(f):
        sb, sm, sq = f['shift_big']
        return (f'the verdict differs between the arms in {len(f["arm_diff"])} of 33 cells'
                + (' (' + '; '.join(f'{ENC[m]} q = {q}' for m, q, _, _ in f['arm_diff']) + ')' if f['arm_diff'] else '')
                + f'; transductive arm: tie {f["tr_counts"][0]}, loss {f["tr_counts"][1]}, gain {f["tr_counts"][2]}, not settled {f["tr_counts"][3]}; '
                f'largest shift of the mean quantum F1 between arms {sb:+.3f} ({ENC[sm]}, q = {sq}, train-only minus transductive); largest mean '
                f'share of test angles outside [-1, 1] on the primary arm {f["outside_max"]:.4f}')
    L.append('- **Preprocessing arms (every step fitted on the train split only, primary, against the earlier transductive MinMax step).** '
             + ' '.join(f'{LABEL[k].capitalize()}: {arm_line(F[k])}.' for k in ('B', 'C', 'A')))
    nh = {k: F[k]['n_higher_any'] for k in KEYS}
    if nh['B'] == 0 and nh['C'] == 0 and nh['A'] == 0:
        L += ['', 'No cell supports a quantum advantage, in any contrast, on F1 or AUC, on either arm, in any of the three readings. '
              'NOT SHOWN is neither a tie nor a loss.', '']
    else:
        L += ['', 'QUANTUM HIGHER verdicts over all contrasts, both metrics and both arms: '
              + ', '.join(f'{LABEL[k]} {nh[k]}' for k in KEYS) + '. By the runbook each is an observed difference on one dataset and is '
              'not called an advantage: ' + ' '.join(
                  f'{LABEL[k].capitalize()}: ' + ('none' if not nh[k] else '; '.join(
                      f'{r.contrast} {r.metric} {r.prep} {cell(r)} ({r.mean_diff:+.3f})' for _, r in F[k]['higher_any'].iterrows())) + '.' for k in KEYS)
              + ' NOT SHOWN is neither a tie nor a loss.', '']

    def sec_line(f):
        a, b_, c_, d_ = f['sec'][(S2, PRIMARY)], f['sec'][(S2, OTHER)], f['sec'][(S4, PRIMARY)], f['sec'][(S1, PRIMARY)]
        return (f'at C = 1 with the rule against an untuned RBF SVM (C = 1): {cs(a)} on the primary arm, {cs(b_)} on the transductive arm; '
                f'at C = 1 with the rule against the tuned RBF SVM: {cs(d_)}; against a tuned linear SVM: {cs(c_)} ('
                + '; '.join(f'{ENC[m].split(" ")[0]} {cs(f["sec_enc"][(S4, m)])}' for m in MODELS) + ')')
    L += ['Secondary contrasts (primary arm unless stated, test F1; counts tie / lower / higher / not settled over 33 cells; table below). '
          + ' '.join(f'{LABEL[k].capitalize()}: {sec_line(F[k])}.' for k in ('B', 'C', 'A')), '']
    return L


def write_readme(out, status, F, R, sbs, ctl_ok, overlap, nodes=None):
    b, c = F['B'], F['C']
    t = transitions(sbs)
    L = ['# Scale v3 extended to seeds 10 to 19 (experiment X5, post hoc extension)', '',
         f'Status of the aggregate: **{status}**. This file is written by `aggregate_ext.py` from the tables, by the',
         'rule and the readings fixed in `RUNBOOK.md` before the run. The statistics are computed by the stored',
         '`../2026-11_scale_v3/aggregate.py`, run on each set of seeds.', '',
         'What was run: the unchanged `../2026-11_scale_v3/run.py` on seeds 10 to 19 (same three encoders, 11 qubit',
         'counts from 20 to the full embedding dimension, four bandwidth factors, two preprocessing arms, same models',
         'and grids as the stored run of seeds 0 to 9). This extension is post hoc: it was specified on 20 Nov 2026,',
         'after the 10-seed results were known. The stored results of `../2026-11_scale_v3` are kept as reported;',
         'nothing here replaces them.', '',
         f'Rows: {b["rows"]} new per-seed rows (2,640 expected), {c["rows"]} with the stored ones (5,280 expected). '
         f'Control: the stored tables are {"reproduced byte for byte" if ctl_ok else "NOT reproduced"} by this script from the '
         'stored parts (`controls.txt`).', '']
    L += verdict_block(F, sbs)
    # ---- cells that changed
    L += ['## Cells whose verdict is not the same in the three readings (primary contrast, primary arm, test F1)', '',
          'Verdict and mean difference per reading. "A to B" and "A to C" use the words fixed in the runbook: repeated (same',
          'verdict), not repeated (the two differ and one of them is NOT SHOWN, which is not a contradiction), contradicted',
          '(two different verdicts among PARITY, QUANTUM LOWER and QUANTUM HIGHER).', '',
          '| encoder | q | A: seeds 0 to 9 (stored) | B: seeds 10 to 19 | C: seeds 0 to 19 (post hoc) | A to B | A to C |', '|---|---|---|---|---|---|---|']
    ch = changed_rows(t)
    L += ch if ch else ['| none | - | - | - | - | - | - |']
    same = int(((t.v_A == t.v_B) & (t.v_B == t.v_C)).sum())
    L += ['', f'{same} of 33 cells read the same in all three readings; {33 - same} are listed above.', '']
    ta = transitions(sbs, 'auc')
    cha = changed_rows(ta)
    L += ['Same table for test AUC:', '',
          '| encoder | q | A: seeds 0 to 9 (stored) | B: seeds 10 to 19 | C: seeds 0 to 19 (post hoc) | A to B | A to C |', '|---|---|---|---|---|---|---|']
    L += cha if cha else ['| none | - | - | - | - | - | - |']
    L += ['']
    # ---- Result 1
    L += ['## Result 1 (criterion C1): concentration threshold without the rule', '',
          'Criterion: at beta = 1, mean over the seeds of the reading of the share of off-diagonal train Gram entries below 1e-3;',
          'the threshold is the bracket between the last grid q with share at most 0.5 and the first with share above 0.5.', '',
          '| encoder | arm | reading | bracket (q_lo, q_hi] | share at q_lo | share at q_hi | seeds per bracket |', '|---|---|---|---|---|---|---|']
    for prep in (PRIMARY, OTHER):
        for m in MODELS:
            for k in KEYS:
                th = R[k]['threshold']
                r = th[(th.prep == prep) & (th.model == m)].iloc[0]
                lo, hi = r['q_lo_last_share_le_0.5'], r['q_hi_first_share_gt_0.5']
                L.append(f'| {ENC[m]} | {prep} | {LABEL[k]} | ({lo}, {hi}] | {agg.fmt(r.get(f"share_q{lo}", np.nan))} | '
                         f'{agg.fmt(r.get(f"share_q{hi}", np.nan))} | {r.seeds_per_bracket} |')
    same_thr = all(F[k]['thr'][(p, m)][:2] == F['A']['thr'][(p, m)][:2] for k in ('B', 'C') for p in (PRIMARY, OTHER) for m in MODELS)
    L += ['', 'Reading: ' + ('the bracket of every encoder and arm is the same in the three readings.' if same_thr else
                             'the bracket differs between readings for at least one encoder or arm (see the table); the stored brackets stay as reported.'), '']
    # ---- Result 2
    L += ['## Result 2 (criterion C2): with the rule, quantum minus tuned RBF', '',
          f'Contrast: test F1 of the quantum kernel SVM at beta = 1/sqrt(q/16), C by inner CV, minus test F1 of `RBF_cv`, paired by seed. '
          f'Margin {MARGIN}, Holm over the 11 q of an encoder inside each reading. Primary arm, by the wording of the stored runbook:', '']
    for m in MODELS:
        L.append(f'- **{ENC[m]}**')
        for k, sw in (('B', '10 seeds'), ('C', '20 seeds')):
            tt = F[k]['c2'][F[k]['c2'].model == m]
            L.append(f'  - {LABEL[k].capitalize()}: {reading_enc(tt, sw)}')
        tt = F['A']['c2'][F['A']['c2'].model == m]
        L.append(f'  - {LABEL["A"].capitalize()}: {reading_enc(tt, "10 seeds")}')
    L += ['', 'Primary contrast per q, primary arm (test F1; mean difference, 90 percent interval, verdict; Holm over the 11 q of an encoder):', '',
          '| encoder | q | A: seeds 0 to 9 (stored) | B: seeds 10 to 19 | C: seeds 0 to 19 (post hoc) | A to B | A to C |', '|---|---|---|---|---|---|---|']
    for _, r in t.iterrows():
        L.append(f'| {ENC[r.model]} | {r.q_label} | ' + ' | '.join(
            f'{r[f"mean_diff_{k}"]:+.3f} [{r[f"ci90_lo_{k}"]:+.3f}, {r[f"ci90_hi_{k}"]:+.3f}] {r[f"verdict_{k}"]}' for k in KEYS)
            + f' | {r.A_to_B} | {r.A_to_C} |')
    L += ['', 'Mean test F1 of the two models and Holm-adjusted p values (equivalence p, two-sided p), primary arm:', '',
          '| encoder | q | A: quantum, tuned RBF, p equivalence, p two-sided | B: same | C: same |', '|---|---|---|---|---|']
    for _, r in t.iterrows():
        L.append(f'| {ENC[r.model]} | {r.q_label} | ' + ' | '.join(
            f'{r[f"mean_quantum_{k}"]:.3f}, {r[f"mean_classical_{k}"]:.3f}, {r[f"p_tost_holm_{k}"]:.3f}, {r[f"p_ttest_holm_{k}"]:.3f}' for k in KEYS) + ' |')
    L += ['', 'Sensitivity arm (transductive), by the wording of the stored runbook:', '']
    for m in MODELS:
        L.append(f'- {ENC[m]}')
        for k, sw in (('B', '10 seeds'), ('C', '20 seeds'), ('A', '10 seeds')):
            tt = F[k]['tr'][F[k]['tr'].model == m]
            L.append(f'  - {LABEL[k].capitalize()}: {reading_enc(tt, sw)}')
    L += ['', 'Pooled over q (descriptive, mean over the 11 q inside a seed, then a paired interval over seeds):', '',
          '| encoder | arm | reading | mean difference | 90 percent interval | 95 percent interval |', '|---|---|---|---|---|---|']
    for prep in (PRIMARY, OTHER):
        for m in MODELS:
            for k in KEYS:
                p = F[k]['pooled']
                r = p[(p.metric == 'f1') & (p.contrast == C2) & (p.prep == prep) & (p.model == m)].iloc[0]
                L.append(f'| {ENC[m]} | {prep} | {LABEL[k]} | {r.mean_diff:+.4f} | [{r.ci90_lo:+.4f}, {r.ci90_hi:+.4f}] | [{r.ci95_lo:+.4f}, {r.ci95_hi:+.4f}] |')
    L += ['', 'Every contrast on the primary arm (count of q by verdict, test F1: PARITY / QUANTUM LOWER / QUANTUM HIGHER / NOT SHOWN; '
          'lowest and highest mean difference with its q):', '',
          '| contrast | encoder | A: seeds 0 to 9 (stored) | B: seeds 10 to 19 | C: seeds 0 to 19 (post hoc) |', '|---|---|---|---|---|']
    for cname in (C2, C3, S1, S2, S3, S4, S5):
        for m in MODELS:
            cellsx = []
            for k in KEYS:
                tt = sel(R[k]['paired_tests'], cname, 'f1', PRIMARY, m)
                lo, hi = tt.loc[tt.mean_diff.idxmin()], tt.loc[tt.mean_diff.idxmax()]
                cellsx.append(f'{cs(cnt(tt))}; {lo.mean_diff:+.3f} ({lo.q_label}) to {hi.mean_diff:+.3f} ({hi.q_label})')
            L.append(f'| {cname} | {ENC[m]} | ' + ' | '.join(cellsx) + ' |')
    L += ['']
    # ---- Result 3
    L += ['## Result 3 (criterion C3): without the rule', '',
          'Quantum kernel SVM at beta = 1 minus `RBF_cv`, primary arm. "Fails from" is the first q with verdict QUANTUM LOWER and',
          'mean difference below -0.03. One-class and collapse counts are taken over the seeds of the reading.', '',
          '| encoder | reading | C by inner CV: fails from q | C by inner CV: one-class in more than half the seeds at q | C = 1: fails from q | '
          'C = 1: collapse in at least half the seeds from q | F1 at full, C by CV / C = 1 / RBF_cv | AUC at full, C by CV / RBF_cv |',
          '|---|---|---|---|---|---|---|---|']
    for m in MODELS:
        for k in KEYS:
            a, s5 = sel(R[k]['paired_tests'], C3, 'f1', PRIMARY, m), sel(R[k]['paired_tests'], S5, 'f1', PRIMARY, m)
            fa = a[(a.verdict == 'QUANTUM LOWER') & (a.mean_diff < -MARGIN)]
            fb = s5[(s5.verdict == 'QUANTUM LOWER') & (s5.mean_diff < -MARGIN)]
            oc = a[a.n_degenerate_quantum > a.n_seeds / 2]
            col = s5[s5.n_collapse_quantum >= s5.n_seeds / 2]
            af, bf = a[a.q_label == 'full'], s5[s5.q_label == 'full']
            L.append(f'| {ENC[m]} | {LABEL[k]} | {fa.iloc[0].q_label if len(fa) else "none"} | {", ".join(oc.q_label) if len(oc) else "none"} | '
                     f'{fb.iloc[0].q_label if len(fb) else "none"} | {col.iloc[0].q_label if len(col) else "none"} | '
                     f'{af.mean_quantum.iloc[0]:.3f} / {bf.mean_quantum.iloc[0]:.3f} / {af.mean_classical.iloc[0]:.3f} | '
                     f'{af.mean_auc_quantum.iloc[0]:.3f} / {af.mean_auc_classical.iloc[0]:.3f} |')
    L += ['', 'Note on reading F1 here: a classifier that predicts every test row positive scores F1 near 0.46 at this prevalence with',
          'AUC 0.5, so a concentrated kernel with a tuned C can avoid an F1 of zero without carrying any signal. The AUC',
          'and one-class columns in the `paired_tests` tables show which cells are of that kind.', '']
    # ---- tuning
    L += ['## Tuning checks', '',
          '| check | A: seeds 0 to 9 (stored) | B: seeds 10 to 19 | C: seeds 0 to 19 (post hoc) |', '|---|---|---|---|',
          f'| cells (of 66) where `RBF_cv` picks a C at the edge of its grid in more than half the seeds | {three(F, lambda f: f["edge_cells"][0])} |',
          f'| cells (of 66) where `RBF_cv` picks gamma = 0.01, its smallest fixed value, in more than half the seeds | {three(F, lambda f: f["gamma_cells"][0])} |',
          f'| share of all seed fits where `RBF_cv` picks gamma = 0.01 | {three(F, lambda f: format(f["gamma_share"], ".2f"))} |',
          f'| share of all seed fits where the wide RBF picks its smallest gamma multiplier (0.01) | {three(F, lambda f: format(f["wide_share"], ".2f"))} |',
          f'| cells (of 33, primary arm) where the jointly tuned quantum arm picks beta = 1/4 most often | {three(F, lambda f: f["beta_quarter_cells"])} |', '',
          'As in the stored run, every tuned kernel sits at the flat end of its bandwidth grid. An RBF short on small gamma would favour the',
          'quantum arm, so the tie and loss readings are conservative for the classical side. Details in the `tuning_summary` tables.', '']
    # ---- limits
    L += ['## Limits', '',
          '- Post hoc. The extension was specified after the 10-seed results were known. Looking at 10 seeds and then at 20 is a second look that '
          'was not planned and the 20-seed test is not adjusted for it. The 10-seed verdicts of the stored run stay the reported result; reading C '
          'stands beside them, not in their place. Seeds 10 to 19 alone are the only reading whose data were not seen before the rule was applied.',
          '- Not an independent replication. Seeds 0 to 9 and 10 to 19 are splits of the same cohort (one dataset, one hospital, one label: insurance '
          'type on MIMIC-CXR embeddings, about 1,900 train and 237 test rows per seed). Agreement between readings A and B shows stability over '
          'resampled splits of one cohort, not replication on new patients.']
    if overlap is not None and len(overlap):
        o = overlap[overlap.identifier == 'dicom_id']
        s = overlap[overlap.identifier == 'subject_id']
        def pct(x):
            lo, hi = f'{100 * x.min():.1f}', f'{100 * x.max():.1f}'
            return lo if lo == hi else f'{lo} to {hi}'
        L.append('- Overlap of seeds (`seed_overlap.csv`, descriptive; where two numbers are given they are the range over the three encoders): two seeds share on average '
                 f'{pct(o.pair_share_inside_0to9_mean)} percent of their images inside seeds 0 to 9, '
                 f'{pct(o.pair_share_inside_10to19_mean)} percent inside seeds 10 to 19 and '
                 f'{pct(o.pair_share_across_halves_mean)} percent across the two halves; '
                 f'{pct(o.share_of_10to19_rows_in_any_of_0to9_mean)} percent of the images of a seed of 10 to 19, and '
                 f'{pct(s.share_of_10to19_rows_in_any_of_0to9_mean)} percent of its patients, occur in at least one of seeds 0 to 9. '
                 'The paired intervals treat the seeds as approximately independent, as the stored run does, so the intervals of reading C may be too narrow. '
                 'No per-row predictions are kept, so there is no patient-clustered interval here.')
    else:
        L.append('- The paired intervals treat the seeds as approximately independent, as the stored run does, although seeds share rows; the intervals of '
                 'reading C may be too narrow. No per-row predictions are kept, so there is no patient-clustered interval here.')
    cpu = ('- CPU type (`RUNBOOK.md`, amendment 1). A part file is reproduced bit for bit on a node of the same CPU type and differs on another type, '
           'because numpy\'s OpenBLAS selects other linear algebra kernels there and the angles then differ at about 1e-5 relative. In the two stored tasks '
           'run again on a node of another type (5 seeds each), 0 of 10 seed values of the quantum test F1 and 1 of 10 seed values of the tuned RBF test F1 '
           '(by 0.031, another gamma selected) moved. The stored run and this run both used nodes of several CPU types, so a verdict close to its threshold '
           'could read differently on other hardware. How many verdicts would move is not measured here.')
    if nodes is not None and len(nodes):
        vc = nodes.openblas_kernel.astype(str).value_counts()
        cpu += (f' Seeds 10 to 19: {len(nodes)} array tasks on {nodes.host.nunique()} nodes; OpenBLAS kernel ' + ', '.join(f'{k_} in {v_} tasks' for k_, v_ in vc.items())
                + ' (`task_nodes.csv`). The stored run did not record the CPU type.')
    L.append(cpu)
    q5 = []
    for k in KEYS:
        x = F[k]['q512']
        q5.append(f'{LABEL[k].capitalize()}: ' + '; '.join(f'{ENC[r.model]} {r.mean_diff:+.3f} [{r.ci90_lo:+.3f}, {r.ci90_hi:+.3f}], lower in {r.n_seeds_lower} of {r.n_seeds} seeds, {r.verdict}'
                                                   for _, r in x.iterrows()))
    L += ['- q = 512 on the primary arm is driven by a few seeds and by test angles outside the fitted range in the stored run (its Limits section). '
          'Mean difference, 90 percent interval, seeds with the quantum arm lower and verdict at q = 512. ' + '. '.join(q5) + '. Quote these only with their interval and the seed count.',
          '- The "QUANTUM LOWER" verdicts use the paired t test with Holm; the exact sign-flip test is a named sensitivity (verdict block above).',
          '- No adjustment is made across the three readings.',
          '- Exact simulation: no shot noise and no device noise.',
          '- NOT SHOWN means the seeds of the reading do not settle the cell; it is not evidence of a difference and not evidence of a tie.', '',
          '## Files', '',
          '| file | content |', '|---|---|',
          '| `RUNBOOK.md` | status (post hoc), what is run, rule, readings fixed in advance, checks before production; dated amendments |',
          '| `run_ext.sbatch` | SLURM array of the production (the stored `run.py`, unchanged, on seeds 10 to 19) |',
          '| `smoke.sbatch`, `repro.sbatch`, `check_repro.py`, `repro_check.csv` | checks before production: smoke on seed 10, stored tasks run again and compared |',
          '| `seed_overlap.py`, `seed_overlap.csv` | shares of images and patients shared between seeds (descriptive) |',
          '| `diag.sbatch`, `diag_pair.py` | diagnosis of the reproduction check (amendment 1 of the runbook) |',
          '| `task_nodes.csv` | node, CPU model and OpenBLAS kernel of every production task of seeds 10 to 19 |',
          '| `aggregate_ext.py`, `agg_ext.sbatch` | aggregation: runs the stored `aggregate.py` on each set of seeds; writes every table below, `controls.txt`, this README and `paper_sentence.md` |',
          '| `scale_all_s10to19.csv` | one row per arm, encoder, q, seed and beta of seeds 10 to 19 (per-seed aggregates, nothing per image or patient); the 20-seed table is `../2026-11_scale_v3/scale_all.csv` plus this file |',
          '| `scale_summary_s10to19.csv`, `scale_summary_s0to19.csv` | mean and standard deviation over seeds per arm, encoder, q and beta |',
          '| `threshold_s10to19.csv`, `threshold_s0to19.csv` | criterion C1: shares by q and the bracket per encoder and arm |',
          '| `paired_tests_s10to19.csv`, `paired_tests_s0to19.csv` | every contrast, F1 and AUC: paired differences, intervals, p values, Holm, verdict |',
          '| `pooled_tests_s10to19.csv`, `pooled_tests_s0to19.csv` | the same contrasts pooled over q (descriptive) |',
          '| `tuning_summary_s10to19.csv`, `tuning_summary_s0to19.csv` | selected hyperparameters and grid-edge shares |',
          '| `prep_shift_s10to19.csv`, `prep_shift_s0to19.csv` | train-only minus transductive, paired by seed |',
          '| `summary_s10to19.md`, `summary_s0to19.md` | all tables of one reading in one page, as written by the stored aggregator |',
          '| `verdicts_side_by_side.csv` | every contrast, metric, arm, encoder and q: the three readings and the comparison words |',
          '| `counts_side_by_side.csv` | verdict counts per contrast, metric, arm and encoder for the three readings |',
          '| `controls.txt` | control of the aggregation: stored tables reproduced byte for byte, stored README numbers reproduced, sign-flip self-check |',
          '| `recount.py`, `recount.txt` | independent recount of the primary and AUC verdicts from the part files |',
          '| `paper_sentence.md` | the numbers the paper needs, three readings |',
          '| `REPRODUCE.md`, `jobs_submitted.txt`, `environment-qml-medimage.txt`, `checksums.md5` | how to rerun, job ids, versions, checksums |', '',
          'The stored tables of seeds 0 to 9 are in `../2026-11_scale_v3`. Parts and logs are on the cluster only:',
          '`/orcd/pool/005/sebasmos/qsc3_scale_v3_s10to19` (new) and `/orcd/pool/005/sebasmos/qsc3_scale_v3` (stored).']
    open(os.path.join(out, 'README.md'), 'w').write('\n'.join(L) + '\n')


def write_paper_sentence(out, status, F, sbs):
    t, ta = transitions(sbs), transitions(sbs, 'auc')
    H = '| quantity | seeds 0 to 9 (stored) | seeds 10 to 19 | seeds 0 to 19 (post hoc) |'

    def extreme(f, which):
        r = f[which]
        return (f'{r.mean_diff:+.3f} ({ENC[r.model]}, q = {r.q_label}), 90 percent interval [{r.ci90_lo:+.3f}, {r.ci90_hi:+.3f}], '
                f'95 percent interval [{r.ci95_lo:+.3f}, {r.ci95_hi:+.3f}], verdict {r.verdict}')
    L = ['# Numbers for the paper: scale v3 at seeds 0 to 9 (stored), 10 to 19 and 0 to 19 (post hoc)', '',
         f'Status of the aggregate: **{status}**. Written by `aggregate_ext.py` from the tables of this folder and of',
         '`../2026-11_scale_v3`. Aggregates only. The stored 10-seed numbers stay the reported result; the 20-seed reading is',
         'post hoc (specified on 20 Nov 2026 after the 10-seed results were known, a second look not adjusted for the first)',
         'and seeds 10 to 19 are further splits of the same cohort, not an independent replication. Counts are tie / quantum',
         'lower / quantum higher / not settled; the rule is unchanged (paired t interval, two one-sided tests at margin 0.03,',
         'Holm over the 11 q of an encoder).', '',
         '## Primary contrast, test F1 (primary arm; quantum kernel SVM with the bandwidth rule minus tuned RBF SVM)', '',
         H, '|---|---|---|---|',
         f'| all 33 cells | {three(F, lambda f: cs(f["counts"]))} |']
    for m in MODELS:
        L.append(f'| {ENC[m]}, 11 cells | {three(F, lambda f: cs(f["enc"][m]))} |')
    L += [f'| mean F1 difference over the 33 cells | {three(F, lambda f: format(f["mean33"], "+.4f"))} |',
          f'| cells with mean difference below zero | {three(F, lambda f: str(f["n_neg"]) + " of 33")} |',
          f'| smallest cell difference | {three(F, lambda f: extreme(f, "lo"))} |',
          f'| largest cell difference | {three(F, lambda f: extreme(f, "hi"))} |',
          f'| cells with quantum lower | {three(F, lambda f: qs_by_enc(f["low"]))} |',
          f'| size of the losses (mean F1 difference) | {three(F, lambda f: (format(f["low"].mean_diff.max(), "+.3f") + " to " + format(f["low"].mean_diff.min(), "+.3f")) if len(f["low"]) else "none")} |',
          f'| cells with quantum higher | {three(F, lambda f: qs_by_enc(f["high"]))} |',
          f'| cells failed by the one-class clause | {three(F, lambda f: qs_by_enc(f["failed"]))} |', '',
          '## Same contrast, test AUC (primary arm)', '',
          H, '|---|---|---|---|',
          f'| all 33 cells | {three(F, lambda f: cs(f["auc_counts"]))} |']
    for m in MODELS:
        L.append(f'| {ENC[m]}, 11 cells | {three(F, lambda f: cs(f["auc_enc"][m]))} |')
    L += [f'| cells that are not a tie on AUC | {three(F, lambda f: qs_by_enc(f["auc_not_tie"]))} |',
          f'| transductive arm, all 33 cells | {three(F, lambda f: cs(f["auc_tr_counts"]))} |', '',
          '## Cells that changed verdict (primary contrast, primary arm, test F1)', '',
          f'Seeds 10 to 19 against the stored verdicts: {trans_sentence(t, "B")}.', '',
          f'All 20 seeds (post hoc) against the stored verdicts: {trans_sentence(t, "C")}.', '']
    wb, wc = t.A_to_B.value_counts(), t.A_to_C.value_counts()
    L += [f'By the words of the runbook, stored against seeds 10 to 19: repeated {int(wb.get("repeated", 0))}, not repeated '
          f'{int(wb.get("not repeated", 0))}, contradicted {int(wb.get("contradicted", 0))}; stored against all 20 seeds: repeated '
          f'{int(wc.get("repeated", 0))}, not repeated {int(wc.get("not repeated", 0))}, contradicted {int(wc.get("contradicted", 0))}.', '',
          '| encoder | q | seeds 0 to 9 (stored) | seeds 10 to 19 | seeds 0 to 19 (post hoc) | stored to 10 to 19 | stored to 0 to 19 |', '|---|---|---|---|---|---|---|']
    ch = changed_rows(t)
    L += ch if ch else ['| none | - | - | - | - | - | - |']
    L += ['', 'Verdict with the mean F1 difference in brackets. Cells not listed read the same in all three readings.', '',
          'Test AUC, cells that changed verdict:', '',
          '| encoder | q | seeds 0 to 9 (stored) | seeds 10 to 19 | seeds 0 to 19 (post hoc) | stored to 10 to 19 | stored to 0 to 19 |', '|---|---|---|---|---|---|---|']
    cha = changed_rows(ta)
    L += cha if cha else ['| none | - | - | - | - | - | - |']
    L += ['', '## Other contrasts (primary arm, test F1, 33 cells)', '',
          H, '|---|---|---|---|',
          f'| jointly tuned (bandwidth factor and C by inner CV, against the wide RBF) | {three(F, lambda f: cs(f["s3_counts"]))} |',
          f'| without the rule (beta = 1), by the F1 verdict alone | {three(F, lambda f: cs(f["c3_counts"]))} |',
          f'| without the rule: lower or failed (lower by the test + failed by the one-class clause) | {three(F, lambda f: str(f["c3_split"][0] + f["c3_split"][1]) + " of 33 (" + str(f["c3_split"][0]) + " + " + str(f["c3_split"][1]) + ")")} |',
          f'| without the rule: tie / higher / not settled after the failed cells are set apart | {three(F, lambda f: cs(f["c3_split"][2:]))} |',
          f'| at C = 1 with the rule against an untuned RBF SVM | {three(F, lambda f: cs(f["sec"][(S2, PRIMARY)]))} |',
          f'| with the rule against a tuned linear SVM | {three(F, lambda f: cs(f["sec"][(S4, PRIMARY)]))} |', '',
          '## Concentration threshold (beta = 1), bracket (q_lo, q_hi]', '',
          '| encoder, arm | seeds 0 to 9 (stored) | seeds 10 to 19 | seeds 0 to 19 (post hoc) |', '|---|---|---|---|']
    for prep in (PRIMARY, OTHER):
        for m in MODELS:
            L.append(f'| {ENC[m]}, {prep} | ' + three(F, lambda f: f'({f["thr"][(prep, m)][0]}, {f["thr"][(prep, m)][1]}]; seeds per bracket {f["thr"][(prep, m)][2]}') + ' |')
    L += ['', '## Preprocessing arm (train-only, primary, against transductive)', '',
          H, '|---|---|---|---|',
          f'| cells whose primary verdict differs between the arms | {three(F, lambda f: str(len(f["arm_diff"])) + " of 33")} |',
          f'| which cells | {three(F, lambda f: "; ".join(ENC[m] + " q = " + q for m, q, _, _ in f["arm_diff"]) if f["arm_diff"] else "none")} |',
          f'| transductive arm, all 33 cells | {three(F, lambda f: cs(f["tr_counts"]))} |', '',
          '## Limitation, by the wording fixed in the runbook', '',
          limitation_sentence(F), '']
    b, c = F['B'], F['C']
    L += ['## Draft sentence (to be placed by the owner; every number is in the tables above)', '',
          f'"In a post hoc extension to the other ten available seeds, run with the same code and read by the same rule, the quantum kernel '
          f'SVM with the bandwidth rule tied the tuned RBF SVM in {b["counts"][0]} of 33 cells, was lower in {b["counts"][1]}, higher in '
          f'{b["counts"][2]} and not settled in {b["counts"][3]} on seeds 10 to 19 (12, 4, 0 and 17 on seeds 0 to 9); with all 20 seeds pooled '
          f'it tied in {c["counts"][0]}, was lower in {c["counts"][1]}, higher in {c["counts"][2]} and not settled in {c["counts"][3]} '
          f'(mean F1 difference over the 33 cells {c["mean33"]:+.3f}; {F["A"]["mean33"]:+.3f} and {b["mean33"]:+.3f} in the two halves). '
          f'The 20 seeds are splits of one cohort, so this is not an independent replication, and the pooled reading is a second, '
          f'unplanned look."', '']
    open(os.path.join(out, 'paper_sentence.md'), 'w').write('\n'.join(L) + '\n')


# ----------------------------------------------------------------------------- controls
def control_stored_readme(fa):
    """Numbers printed in the stored README (seeds 0 to 9) recomputed here from the stored tables."""
    exp = [
        ('primary F1 counts tie/lower/higher/not settled', fa['counts'], (12, 4, 0, 17)),
        ('primary F1, cells below zero', fa['n_neg'], 31),
        ('primary F1, MedSigLIP', fa['enc']['medsiglip-448'], (1, 4, 0, 6)),
        ('primary F1, RAD-DINO', fa['enc']['rad-dino'], (8, 0, 0, 3)),
        ('primary F1, ViT-B/32', fa['enc']['vit-patch32-cls'], (3, 0, 0, 8)),
        ('AUC counts, primary arm', fa['auc_counts'], (30, 0, 0, 3)),
        ('AUC ties per encoder', tuple(fa['auc_enc'][m][0] for m in MODELS), (9, 11, 10)),
        ('AUC ties, transductive arm', fa['auc_tr_counts'][0], 33),
        ('jointly tuned counts', fa['s3_counts'], (22, 1, 0, 10)),
        ('without the rule, lower/failed/tie/higher/not settled', fa['c3_split'], (21, 3, 1, 0, 8)),
        ('without the rule, lower per encoder', tuple(fa['c3_low_enc'][m] for m in MODELS), (10, 4, 7)),
        ('without the rule, by the F1 verdict alone', fa['c3_counts'], (1, 21, 0, 11)),
        ('cells whose verdict differs between arms', len(fa['arm_diff']), 4),
        ('transductive arm counts', fa['tr_counts'], (11, 3, 0, 19)),
        ('brackets, primary arm', tuple(fa['thr'][(PRIMARY, m)][:2] for m in MODELS), (('48', '64'), ('48', '64'), ('64', '96'))),
        ('C = 1 against untuned RBF, primary arm', fa['sec'][(S2, PRIMARY)], (33, 0, 0, 0)),
        ('C = 1 against untuned RBF, transductive arm', fa['sec'][(S2, OTHER)], (31, 0, 0, 2)),
        ('against tuned linear SVM', fa['sec'][(S4, PRIMARY)], (5, 6, 0, 22)),
        ('RBF_cv gamma = 0.01 in more than half the seeds, cells of 66', fa['gamma_cells'][0], 49),
        ('RBF_cv gamma = 0.01, percent of seed fits', round(100 * fa['gamma_share']), 72),
        ('wide RBF smallest multiplier, percent of seed fits', round(100 * fa['wide_share']), 22),
        ('losses that stay below 0.05 under sign-flip with Holm', [(r.model, r.q_label, round(float(r.p_signflip_holm), 3)) for _, r in fa['sf_low_kept'].iterrows()],
         [('medsiglip-448', '48', 0.021)]),
        ('lowest cell difference', (fa['lo'].model, fa['lo'].q_label, round(float(fa['lo'].mean_diff), 3)), ('rad-dino', '512', -0.125)),
    ]
    lines, ok = [], True
    for name, got, want in exp:
        good = got == want
        ok = ok and good
        lines.append(f'  {"ok  " if good else "DIFF"} {name}: {got}' + ('' if good else f' (stored README: {want})'))
    return ok, lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--new-parts', default=NEW_PARTS)
    ap.add_argument('--stored-parts', default=STORED_PARTS)
    ap.add_argument('--work', default=WORK)
    ap.add_argument('--out', default=HERE)
    a = ap.parse_args()
    out = a.out
    os.makedirs(out, exist_ok=True)
    os.makedirs(a.work, exist_ok=True)
    ctl = ['Controls of aggregate_ext.py (written by the script)', '']
    worst = selfcheck_signflip()
    ctl += [f'1. Sign-flip p value: the split enumeration against the stored function on 31 test vectors of 3 to 16 values, '
            f'largest absolute difference {worst:.1e} ({"ok" if worst < 1e-12 else "DIFF"}).', '']
    sf_ok = worst < 1e-12

    n_new = len(glob.glob(os.path.join(a.new_parts, '*.csv')))
    n_old = len(glob.glob(os.path.join(a.stored_parts, '*.csv')))
    both = os.path.join(a.work, 'parts_s0to19')
    n_both = link_parts(both, [a.stored_parts, a.new_parts])
    dirs = {'A': os.path.join(a.work, 's0to9_control'), 'B': os.path.join(a.work, 's10to19'), 'C': os.path.join(a.work, 's0to19')}
    parts = {'A': a.stored_parts, 'B': a.new_parts, 'C': both}
    for k in KEYS:
        run_stored_main(parts[k], dirs[k], SEEDS[k])
        got = sorted(pd.read_csv(os.path.join(dirs[k], 'scale_all.csv'), usecols=['seed']).seed.unique().tolist())
        if got != SEEDS[k]:
            sys.exit(f'reading {k}: seeds found {got}, expected {SEEDS[k]}: stop')

    # ---- control: reading A recomputed here against the stored files
    ctl += ['2. Reading A (seeds 0 to 9) recomputed by this script from the stored parts, against the stored files of ../2026-11_scale_v3 (md5):']
    md5_ok = True
    for fn in CONTROL_FILES:
        x, y = md5(os.path.join(dirs['A'], fn)), md5(os.path.join(STORED, fn))
        md5_ok = md5_ok and x == y
        ctl.append(f'  {"ok  " if x == y else "DIFF"} {fn} {x}' + ('' if x == y else f' (stored {y})'))
    ctl.append(f'  {"all identical" if md5_ok else "NOT identical"} ({len(CONTROL_FILES)} files; the stored README.md was edited by hand on 12 Nov 2026 and is not compared)')
    ctl.append('')

    # ---- tables of readings B and C into this folder
    for k in ('B', 'C'):
        for name in TABLES:
            shutil.copyfile(os.path.join(dirs[k], name + '.csv'), os.path.join(out, name + SUFFIX[k] + '.csv'))
        head = (f'Reading {k}: {LABEL[k]}. Written by the stored aggregator `../2026-11_scale_v3/aggregate.py`, run by `aggregate_ext.py` '
                f'on the part files of these seeds. The line on the v2 check does not apply to this reading.\n\n')
        body = open(os.path.join(dirs[k], 'summary.md')).read()
        open(os.path.join(out, 'summary' + SUFFIX[k] + '.md'), 'w').write(head + body)
    shutil.copyfile(os.path.join(dirs['B'], 'scale_all.csv'), os.path.join(out, 'scale_all_s10to19.csv'))

    # ---- readings: A from the stored folder as reported, B and C from this folder
    R = {'A': read_tables(STORED), 'B': read_tables(out, SUFFIX['B']), 'C': read_tables(out, SUFFIX['C'])}
    alls = {'A': os.path.join(STORED, 'scale_all.csv'), 'B': os.path.join(out, 'scale_all_s10to19.csv'), 'C': os.path.join(dirs['C'], 'scale_all.csv')}
    for k in KEYS:
        df = read_csv(alls[k])
        R[k]['rows'] = len(df)
        R[k]['ps'] = agg.per_seed_table(df)
    F = {k: facts(R[k]) for k in KEYS}
    exp_rows = {'A': 2640, 'B': 2640, 'C': 5280}
    rows_ok = all(F[k]['rows'] == exp_rows[k] for k in KEYS) and all(int(F[k]['c2'].n_seeds.min()) == len(SEEDS[k]) for k in KEYS)
    ok3, lines = control_stored_readme(F['A'])
    ctl += ['3. Numbers of the stored README (seeds 0 to 9) recomputed by the functions that write the new README, from the stored tables:'] + lines
    ctl += [f'  {"all reproduced" if ok3 else "NOT all reproduced"}', '',
            f'4. Rows: reading A {F["A"]["rows"]} (2,640 expected), reading B {F["B"]["rows"]} (2,640 expected), reading C {F["C"]["rows"]} '
            f'(5,280 expected); part files: stored {n_old}, new {n_new}, both {n_both} (132, 132 and 264 expected); '
            f'seeds per cell in the primary contrast: A {int(F["A"]["c2"].n_seeds.min())} to {int(F["A"]["c2"].n_seeds.max())}, '
            f'B {int(F["B"]["c2"].n_seeds.min())} to {int(F["B"]["c2"].n_seeds.max())}, C {int(F["C"]["c2"].n_seeds.min())} to {int(F["C"]["c2"].n_seeds.max())}.', '']
    complete = rows_ok and n_new == 132 and n_old == 132
    if not (md5_ok and sf_ok):
        status = 'CONTROL FAILED (stored tables not reproduced, see controls.txt): not a reported result'
    elif not complete:
        status = f'INCOMPLETE ({F["B"]["rows"]} of 2,640 new rows, {n_new} of 132 new parts): not a reported result'
    elif not ok3:
        status = 'COMPLETE, but a number of the stored README is not reproduced by the text functions (see controls.txt)'
    else:
        status = 'COMPLETE'
    ctl += [f'Status: {status}']
    open(os.path.join(out, 'controls.txt'), 'w').write('\n'.join(ctl) + '\n')

    sbs = side_by_side(R)
    sbs.to_csv(os.path.join(out, 'verdicts_side_by_side.csv'), index=False)
    count_table(R).to_csv(os.path.join(out, 'counts_side_by_side.csv'), index=False)
    ov_path = os.path.join(out, 'seed_overlap.csv')
    overlap = pd.read_csv(ov_path) if os.path.exists(ov_path) else None
    nd_path = os.path.join(out, 'task_nodes.csv')
    nodes = pd.read_csv(nd_path) if os.path.exists(nd_path) else None
    write_readme(out, status, F, R, sbs, md5_ok, overlap, nodes)
    write_paper_sentence(out, status, F, sbs)
    print('\n'.join(ctl))
    print()
    print(open(os.path.join(out, 'paper_sentence.md')).read())
    if not (md5_ok and sf_ok):
        sys.exit(1)


if __name__ == '__main__':
    main()
