#!/usr/bin/env python
"""
aggregate_cpu.py: results/2026-11_scale_v3_cpu_check (how much does the CPU type matter for scale v3?).

Complete sets of part files of the STORED design (66 tasks x 20 seeds, stored grids, stored run.py), one
per family of numerical code paths found on the cluster (RUNBOOK.md):

  haswell     nodes without AVX-512: OpenBLAS Haswell or Zen kernels, numpy on its AVX2 paths
  cooperlake  AVX-512 nodes with BF16 as they run: OpenBLAS SkylakeX kernels in numpy's library and
              Cooperlake kernels in scipy's library
  skylakex    OpenBLAS SkylakeX kernels in both libraries on an AVX-512 node (third side, if it was run)

The stored aggregator, results/2026-11_scale_v3/aggregate.py, is imported from its file (not copied, not
edited, no bytecode written) and run on each side for seeds 0 to 9, 10 to 19 and 0 to 19.  For every pair
of sides this script counts, per reading and contrast, the verdicts that differ, the largest change of a
cell mean and the seed-level values that moved; and it checks every stored part (seeds 0 to 9 of
../2026-11_scale_v3, seeds 10 to 19 of ../2026-11_scale_v3_seeds10to19) against every side.

Writes paired_tests_<side>_<reading>.csv, threshold_<side>_<reading>.csv, cpu_verdicts.csv,
cpu_summary.csv, cpu_seed_values.csv, stored_match.csv, stored_match_tasks.csv, controls.txt, README.md
and paper_sentence.md.  Reads per-seed aggregate rows only.

  python results/2026-11_scale_v3_cpu_check/aggregate_cpu.py [--work DIR] [--out DIR]
"""
import argparse
import contextlib
import glob
import hashlib
import importlib.util
import io
import itertools
import os
import shutil
import sys

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
STORED = os.path.join(RES, '2026-11_scale_v3')
EXT = os.path.join(RES, '2026-11_scale_v3_seeds10to19')
BASE = '/orcd/pool/005/sebasmos/qsc3_scale_v3_widegrid'
SIDE_PARTS = {'haswell': [os.path.join(BASE, 'cpu', 'haswell', 'parts'), os.path.join(BASE, 'parts', 'stored_format')],
              'cooperlake': [os.path.join(BASE, 'cpu', 'cooperlake', 'parts')],
              'skylakex': [os.path.join(BASE, 'cpu', 'skylakex', 'parts')]}
STORED_PARTS = {'A': '/orcd/pool/005/sebasmos/qsc3_scale_v3/parts', 'B': '/orcd/pool/005/sebasmos/qsc3_scale_v3_s10to19/parts'}
WORK = os.path.join(BASE, 'cpu', 'agg')
AGG_MD5 = '26cd954e95861192e87ea60a0b74f0da'
ALL_SIDES = ['haswell', 'cooperlake', 'skylakex']
MAIN = ('haswell', 'cooperlake')
WORD = {'haswell': 'AVX2 (Haswell or Zen kernels)', 'cooperlake': 'AVX-512 with BF16 (SkylakeX and Cooperlake kernels)',
        'skylakex': 'SkylakeX kernels in both libraries'}
SHORT = {'haswell': 'AVX2', 'cooperlake': 'AVX-512 with BF16', 'skylakex': 'SkylakeX in both'}
READINGS = {'A': list(range(10)), 'B': list(range(10, 20)), 'C': list(range(20))}
CHUNKS = {'A': ['s0-4', 's5-9'], 'B': ['s10-14', 's15-19'], 'C': ['s0-4', 's5-9', 's10-14', 's15-19']}
LABEL = {'A': 'seeds 0 to 9', 'B': 'seeds 10 to 19', 'C': 'seeds 0 to 19'}
C2 = 'C2_primary_Qcv_rule_minus_RBFcv'
PRIMARY = 'train_only'
TIMING = ['t_kernel_s', 't_total_s']
KEY = ['prep', 'model', 'q_label', 'seed', 'beta_name']
ARMS = [('q_cv_rule', 'quantum, rule, C by CV'), ('q_sel', 'quantum, jointly tuned'), ('q_c1_rule', 'quantum, rule, C = 1'),
        ('q_cv_beta1', 'quantum, beta = 1, C by CV'), ('q_c1_beta1', 'quantum, beta = 1, C = 1'), ('rbfcv', 'tuned RBF'),
        ('rbfwide', 'wide RBF'), ('rbf_c1', 'RBF, C = 1'), ('lincv', 'tuned linear'), ('lin_c1', 'linear, C = 1')]

_p = os.path.join(STORED, 'aggregate.py')
if hashlib.md5(open(_p, 'rb').read()).hexdigest() != AGG_MD5:
    sys.exit('stored aggregate.py differs from its checksum: stop')
_spec = importlib.util.spec_from_file_location('stored_aggregate', _p)
agg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(agg)
MODELS, Q_ORDER, ENC, PREPS = agg.MODELS, agg.Q_ORDER, agg.ENC, agg.PREPS
_stored_signflip = agg.signflip_p


def _half_sums(x):
    signs = ((np.arange(2 ** len(x))[:, None] >> np.arange(len(x))) & 1) * 2 - 1
    return (signs * x).sum(axis=1)


def signflip_ext(d):
    """The stored exact sign-flip p value; above 16 seeds the same value from the sums of two halves (as in the seeds 10 to 19 folder)."""
    d = np.asarray(d, dtype=float)
    if len(d) <= 16:
        return _stored_signflip(d)
    n = len(d)
    means = np.abs(np.add.outer(_half_sums(d[:n // 2]), _half_sums(d[n // 2:]))) / n
    return float((means >= abs(d.mean()) - 1e-12).mean())


def run_stored_main(parts_dir, out_dir, seeds):
    os.makedirs(out_dir, exist_ok=True)
    agg.SEEDS = list(seeds)
    agg.EXPECTED_ROWS = len(agg.PREPS) * len(agg.MODELS) * len(agg.Q_ORDER) * len(seeds) * len(agg.BETAS)
    agg.signflip_p = signflip_ext
    argv = sys.argv
    sys.argv = ['aggregate.py', '--parts', parts_dir, '--out', out_dir]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            agg.main()
    finally:
        sys.argv = argv


def files_of(sources, chunks=None):
    fs = []
    for src in sources:
        for p in sorted(glob.glob(os.path.join(src, '*.csv'))):
            if chunks is None or any(p.endswith(f'__{c}.csv') for c in chunks):
                fs.append(p)
    return fs


def link(dst, sources, chunks):
    if os.path.isdir(dst):
        shutil.rmtree(dst)
    os.makedirs(dst)
    fs = files_of(sources, chunks)
    for p in fs:
        os.symlink(p, os.path.join(dst, os.path.basename(p)))
    return len(fs)


def v4(v):
    v = str(v)
    return 'PARITY' if v.startswith('PARITY') else v


def cnt(v):
    v = pd.Series(v).map(v4)
    return (int((v == 'PARITY').sum()), int((v == 'QUANTUM LOWER').sum()), int((v == 'QUANTUM HIGHER').sum()), int((v == 'NOT SHOWN').sum()))


def cs(c):
    return ' / '.join(str(x) for x in c)


def read_parts(folders, chunks=None):
    fs = files_of(folders, chunks)
    # exact parsing: the default float parser of pandas can be off by one unit in the last place, which would hide or invent a last-digit difference
    df = pd.concat([pd.read_csv(p, float_precision='round_trip') for p in fs], ignore_index=True)
    df['q_label'] = df['q_label'].astype(str)
    df['rbfcv_gamma'] = df['rbfcv_gamma'].astype(str).map(lambda s: s if s == 'scale' else repr(float(s)))
    return df


def equal_units(a, b, tol=0.0):
    """Per (arm, encoder, q, seed): True if every column other than the two timing columns is equal in the two frames
    (tol = 0: exactly; tol > 0: numeric columns within tol, text columns exactly)."""
    cols = [c for c in a.columns if c not in TIMING + KEY]
    a = a.set_index(KEY).sort_index()
    b = b.set_index(KEY).reindex(a.index)
    eq = pd.Series(True, index=a.index)
    for c in cols:
        x, y = a[c], b[c]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            xv, yv = x.to_numpy(dtype=float), y.to_numpy(dtype=float)
            e = (np.abs(xv - yv) <= tol) | (np.isnan(xv) & np.isnan(yv))
        else:
            e = x.astype(str).to_numpy() == y.astype(str).to_numpy()
        eq &= e
    return eq.groupby(level=['prep', 'model', 'q_label', 'seed']).all()


# ----------------------------------------------------------------------------- texts
def stored_tables():
    return {'A': pd.read_csv(os.path.join(STORED, 'paired_tests.csv'), dtype={'q_label': str}),
            'B': pd.read_csv(os.path.join(EXT, 'paired_tests_s10to19.csv'), dtype={'q_label': str}),
            'C': pd.read_csv(os.path.join(EXT, 'paired_tests_s0to19.csv'), dtype={'q_label': str})}


def differ_sentence(t):
    """The wording fixed in RUNBOOK.md for one pair of sides, reading, contrast, metric and arm (t: rows of cpu_verdicts.csv)."""
    d = t[t.verdict_differs == 1]
    if not len(d):
        return 'no verdict differs between the two CPU types'
    a, b = t.side_a.iloc[0], t.side_b.iloc[0]
    return (f'{len(d)} of {len(t)} verdicts differ between the two CPU types: '
            + '; '.join(f'{ENC[r.model]} q = {r.q_label} ({v4(r.verdict_a)} on {SHORT[a]}, {v4(r.verdict_b)} on {SHORT[b]})' for _, r in d.iterrows()))


def write_texts(out, status, sides, pairs, T, TH, V, SV, SM, M):
    st = stored_tables()
    main = MAIN if MAIN in pairs else pairs[0]
    pname = lambda p: f'{SHORT[p[0]]} against {SHORT[p[1]]}'        # noqa: E731

    def vsel(pair, rk, contrast=C2, metric='f1', prep=PRIMARY):
        return V[(V.side_a == pair[0]) & (V.side_b == pair[1]) & (V.reading == rk) & (V.contrast == contrast) & (V.metric == metric) & (V.prep == prep)]

    def sm(pair, rk, contrast=C2, metric='f1', prep=PRIMARY):
        return SM[(SM.side_a == pair[0]) & (SM.side_b == pair[1]) & (SM.reading == rk) & (SM.contrast == contrast) & (SM.metric == metric) & (SM.prep == prep)].iloc[0]

    def side_counts(side, rk, contrast=C2, metric='f1', prep=PRIMARY):
        t = T[(side, rk)]
        return cnt(t[(t.contrast == contrast) & (t.metric == metric) & (t.prep == prep)].verdict)

    def stored_counts(rk, contrast=C2, metric='f1', prep=PRIMARY):
        t = st[rk]
        return cnt(t[(t.contrast == contrast) & (t.metric == metric) & (t.prep == prep)].verdict)

    def stored_vs_side(rk, side, contrast=C2, metric='f1', prep=PRIMARY):
        t, u = st[rk], T[(side, rk)]
        a = t[(t.contrast == contrast) & (t.metric == metric) & (t.prep == prep)].set_index(['model', 'q_label']).verdict.map(v4)
        b = u[(u.contrast == contrast) & (u.metric == metric) & (u.prep == prep)].set_index(['model', 'q_label']).verdict.map(v4).reindex(a.index)
        return [(m, q, a[(m, q)], b[(m, q)]) for (m, q) in a.index if a[(m, q)] != b[(m, q)]]

    def table(metric, prep=PRIMARY, contrast=C2):
        L = ['| reading | stored tables (mixed nodes, as reported) | ' + ' | '.join(WORD[s] for s in sides) + ' | '
             + ' | '.join(f'verdicts that differ, {pname(p)}' for p in pairs) + ' |', '|---|---|' + '---|' * (len(sides) + len(pairs))]
        for rk in READINGS:
            L.append(f'| {LABEL[rk]} | {cs(stored_counts(rk, contrast, metric, prep))} | ' + ' | '.join(cs(side_counts(s, rk, contrast, metric, prep)) for s in sides) + ' | '
                     + ' | '.join(f'{int(sm(p, rk, contrast, metric, prep).verdicts_that_differ)} of 33' for p in pairs) + ' |')
        return L

    contrasts = [c[0] for c in agg.CONTRASTS]
    mech_p = os.path.join(out, 'mechanism.csv')
    mech = pd.read_csv(mech_p) if os.path.exists(mech_p) else None
    ma, mb = M[M.stored_run.str.startswith('seeds 0')], M[M.stored_run.str.startswith('seeds 10')]

    def match_counts(x):
        vc = x.equal_to.value_counts()
        return ', '.join((f'{v} equal {k}' if not k.startswith('no side') else f'{v} equal {k}') for k, v in vc.items())

    def task_types(x):
        o = {}
        for _, g in x.groupby('task'):
            s = set(g.equal_to) - {'every side'}
            k = 'every side (the sides are identical there)' if not s else next(iter(s)) if len(s) == 1 else 'mixed (' + ' / '.join(sorted(s)) + ')'
            o[k] = o.get(k, 0) + 1
        return '; '.join(f'{k}: {v} tasks' for k, v in sorted(o.items(), key=lambda kv: -kv[1]))

    L = ['# Scale v3: how much does the CPU type matter? (post hoc check)', '',
         f'Status of the aggregate: **{status}**. This file is written by `aggregate_cpu.py` from the tables, by the wording fixed in `RUNBOOK.md`',
         'before the production. The statistics are computed by the stored `../2026-11_scale_v3/aggregate.py`, run on each set of part files.', '',
         'What was run: the stored design of scale v3 (the stored `run.py`, unchanged, stored grids; 66 tasks x 20 seeds) once per family of numerical',
         'code paths found on the cluster: ' + '; '.join(f'**{s}**, {WORD[s]}' for s in sides) + '. The reason: a part file is reproduced bit for bit on a node',
         'of the same family and not on another, and the stored run of seeds 0 to 9 used nodes of several families without recording which.', '',
         'This check is post hoc (specified on 20 Nov 2026, after every result on the stored grids was known). The stored results stay as reported.', '',
         '## Verdict in plain words (counts are tie / quantum lower / quantum higher / not settled over 33 cells)', '',
         'Primary contrast (quantum kernel SVM with the bandwidth rule minus tuned RBF SVM), primary arm, test F1:', '']
    L += table('f1')
    L += ['', 'Same contrast, test AUC:', '']
    L += table('auc')
    L += ['']
    for p in pairs:
        L.append(f'- **Primary contrast, test F1, {pname(p)}, by the wording fixed in the runbook.** ' + ' '.join(f'{LABEL[rk].capitalize()}: {differ_sentence(vsel(p, rk))}.' for rk in READINGS))
        L.append(f'- **Primary contrast, test AUC, {pname(p)}.** ' + ' '.join(f'{LABEL[rk].capitalize()}: {differ_sentence(vsel(p, rk, metric="auc"))}.' for rk in READINGS))
        L.append(f'- **Size of the change, primary contrast, primary arm, {pname(p)}.** ' + ' '.join(
            f'{LABEL[rk].capitalize()}: {int(sm(p, rk).seed_values_moved)} of {int(sm(p, rk).seed_values)} seed-level F1 differences are not exactly equal ({int(sm(p, rk)["seed_values_moved_by_more_than_1e-9"])} by more than 1e-9, the others in the last digit), the largest change {sm(p, rk).largest_abs_change_of_a_seed_value:.3f}; '
            f'the mean F1 difference of a cell changed by at most {sm(p, rk).largest_abs_change_of_a_cell_mean_difference:.4f} and the mean AUC difference by at most '
            f'{sm(p, rk, metric="auc").largest_abs_change_of_a_cell_mean_difference:.4f}.' for rk in READINGS))
    p = main
    for rk in READINGS:
        x = SV[(SV.side_a == p[0]) & (SV.side_b == p[1]) & (SV.reading == rk) & (SV.prep == PRIMARY) & (SV.what == 'model') & (SV.metric == 'f1')]
        L.append(f'- **Seed-level test F1 per model, {LABEL[rk]}, primary arm, {pname(p)}** (of {int(x["values"].iloc[0])} values: not exactly equal, of which by more than 1e-9, largest change): '
                 + '; '.join(f'{r.label} {int(r.values_moved)}, {int(r["values_moved_by_more_than_1e-9"])}, {r.max_abs_change:.3f}' for _, r in x.iterrows()) + '.')
    for p in pairs:
        L.append(f'- **Every contrast, primary arm, test F1, {pname(p)}: verdicts that differ** (seeds 0 to 9, 10 to 19, 0 to 19): '
                 + '; '.join(f'{c} {", ".join(str(int(sm(p, rk, c).verdicts_that_differ)) for rk in READINGS)}' for c in contrasts) + '.')
        L.append(f'- **Transductive arm, primary contrast, test F1, {pname(p)}.** ' + ' '.join(f'{LABEL[rk].capitalize()}: {differ_sentence(vsel(p, rk, prep="transductive"))}.' for rk in READINGS))
    cols = ['prep', 'model', 'q_lo_last_share_le_0.5', 'q_hi_first_share_gt_0.5']
    same_thr = all(TH[(sides[0], rk)][cols].reset_index(drop=True).equals(TH[(s, rk)][cols].reset_index(drop=True)) for rk in READINGS for s in sides[1:])
    L.append('- **Concentration threshold (beta = 1).** ' + ('The bracket of every encoder and arm is the same on every side in the three readings.' if same_thr else
                                                              'The bracket differs between sides for at least one encoder, arm or reading (tables `threshold_<side>_<reading>.csv`).'))
    for rk in READINGS:
        parts = []
        for s in sides:
            d = stored_vs_side(rk, s)
            parts.append(f'from the side {s} in {len(d)} of 33 cells' + (' (' + '; '.join(f'{ENC[m]} q = {q}: {a} stored, {b}' for m, q, a, b in d) + ')' if d else ''))
        L.append(f'- **Stored tables against each side, primary contrast, test F1, {LABEL[rk]}.** The stored verdict differs ' + '; '.join(parts) + '.')
    L.append(f'- **Which code paths the stored parts were computed on** ("equal" means equal in every column other than the two timing columns). Seeds 0 to 9 '
             f'(`../2026-11_scale_v3`, CPU type not recorded): of {len(ma)} (cell, seed) units, {match_counts(ma)}; by task (66 tasks, 10 seeds each): {task_types(ma)}. '
             f'Seeds 10 to 19 (`../2026-11_scale_v3_seeds10to19`): of {len(mb)} units, {match_counts(mb)}; by task: {task_types(mb)}.')
    if mech is not None and len(mech):
        g = lambda prec, step: mech[(mech.input_precision == prec) & (mech.step == step)].iloc[0]      # noqa: E731
        L.append('- **Mechanism, one task and seed (`mechanism.csv`).** Difference between OpenBLAS Haswell and SkylakeX kernels in the angle features: '
                 f'{g("float32", "3_angles").max_abs_diff:.1e} with the float32 embeddings as stored (after the scaler {g("float32", "1_scaled").max_abs_diff:.1e}, after the PCA '
                 f'{g("float32", "2_pca").max_abs_diff:.1e}) against {g("float64", "3_angles").max_abs_diff:.1e} when the same embeddings are cast to float64 first (after the scaler '
                 f'{g("float64", "1_scaled").max_abs_diff:.1e}, after the PCA {g("float64", "2_pca").max_abs_diff:.1e}). The difference arises in the PCA, which runs in float32. '
                 'Whether a float64 preprocessing removes the dependence of the verdicts was not run.')
    L += ['', '## Verdicts that differ, every contrast and pair of sides (primary arm)', '',
          '| pair of sides | contrast | metric | reading | first side | second side | differ | which cells (first / second) | largest change of a cell mean difference | seed values not exactly equal (by more than 1e-9) |', '|---|---|---|---|---|---|---|---|---|---|']
    for _, r in SM[SM.prep == PRIMARY].iterrows():
        L.append(f'| {pname((r.side_a, r.side_b))} | {r.contrast} | {r.metric} | {LABEL[r.reading]} | {r.counts_a} | {r.counts_b} | {int(r.verdicts_that_differ)} | {r.which if isinstance(r.which, str) and r.which else "none"} | '
                 f'{r.largest_abs_change_of_a_cell_mean_difference:.4f} | {int(r.seed_values_moved)} ({int(r["seed_values_moved_by_more_than_1e-9"])}) of {int(r.seed_values)} |')
    L += ['', f'## Primary contrast per q, {pname(main)} (primary arm, test F1; mean difference, 90 percent interval, verdict)', '']
    for rk in READINGS:
        L += [f'{LABEL[rk].capitalize()}:', '', f'| encoder | q | {SHORT[main[0]]} | {SHORT[main[1]]} | differs |', '|---|---|---|---|---|']
        for _, r in vsel(main, rk).iterrows():
            L.append(f'| {ENC[r.model]} | {r.q_label} | {r.mean_diff_a:+.3f} [{r.ci90_lo_a:+.3f}, {r.ci90_hi_a:+.3f}] {r.verdict_a} | '
                     f'{r.mean_diff_b:+.3f} [{r.ci90_lo_b:+.3f}, {r.ci90_hi_b:+.3f}] {r.verdict_b} | {"yes" if r.verdict_differs else ""} |')
        L.append('')
    L += ['## Limits', '',
          '- Post hoc. The stored verdicts stay the reported result; the sides here are further computations of the same design on the same seeds.',
          '- The families were found by a survey of the node types of the cluster (seed 0 of two tasks per type, `survey_families.csv`). A family that the survey did not meet would show up as stored units that equal no side.',
          '- The haswell side was computed on nodes of any type with the AVX-512 paths of OpenBLAS and numpy switched off; this reproduces what nodes without AVX-512 compute (checked on two tasks before the production and against every stored part above).',
          '- A difference between sides is a difference between two valid computations of the same quantities, not an error of either: the float32 PCA differs in its last digits and discrete steps (support vectors, predictions next to the boundary, a selected hyperparameter) follow.',
          '- One dataset, one label, 20 splits of one cohort; exact simulation.', '',
          '## Files', '',
          '| file | content |', '|---|---|',
          '| `RUNBOOK.md` | status (post hoc), what was known, the sides, the wording per outcome, checks before production; dated amendments |',
          '| `emu.sbatch`, `mech.py`, `mechanism.csv` | before the runbook: do environment settings reproduce the difference between CPU types, and the float32 against float64 test |',
          '| `survey.sbatch`, `survey_submit.sh`, `survey_jobs*.txt`, `survey_families.csv` | before the runbook: which values each node type computes |',
          '| `make_node_lists.sh`, `nodes_*.txt`, `exclude_*.txt`, `node_shapes.csv` | node lists by CPU family (no Slurm feature exists for it) |',
          '| `run_cpu.sbatch` | SLURM array of one side (the stored `run.py`, unchanged) |',
          '| `aggregate_cpu.py`, `agg_cpu.sbatch` | aggregation: runs the stored `aggregate.py` on each side and reading; writes every table below, `controls.txt`, this README and `paper_sentence.md` |',
          '| `paired_tests_<side>_<reading>.csv`, `threshold_<side>_<reading>.csv` | the stored tables per side and reading (A seeds 0 to 9, B seeds 10 to 19, C seeds 0 to 19) |',
          '| `cpu_verdicts.csv` | every pair of sides, contrast, metric, arm, reading, encoder and q: both verdicts and whether they differ |',
          '| `cpu_summary.csv` | per pair, contrast, metric, arm and reading: verdicts that differ, largest change of a cell mean, seed values moved |',
          '| `cpu_seed_values.csv` | per pair, model and contrast: seed-level values that moved, largest and mean change |',
          '| `stored_match.csv`, `stored_match_tasks.csv` | every stored (cell, seed) unit and task: which side it equals |',
          '| `recount_cpu.py`, `recount_cpu.txt` | independent recount from the part files |',
          '| `task_nodes_cpu.csv` | node, CPU model, settings and OpenBLAS kernels of every production task |',
          '| `paper_sentence.md` | the numbers the paper needs |',
          '| `REPRODUCE.md`, `jobs_submitted.txt`, `checksums.md5` | how to rerun, job ids, checksums |', '',
          'Part files are on the cluster only: `/orcd/pool/005/sebasmos/qsc3_scale_v3_widegrid/cpu` (and `parts/stored_format` of the wide-grid run for the primary arm of the haswell side).']
    open(os.path.join(out, 'README.md'), 'w').write('\n'.join(L) + '\n')

    S = ['# Numbers for the paper: CPU-type check of scale v3 (post hoc)', '',
         f'Status of the aggregate: **{status}**. Written by `aggregate_cpu.py`. Aggregates only. The stored design was computed on all 20 seeds once per family of',
         'numerical code paths: ' + '; '.join(f'{s} ({WORD[s]})' for s in sides) + '. Counts are tie / quantum lower / quantum higher / not settled over the 33 cells',
         'of the primary arm, by the unchanged rule. The stored verdicts stay the reported result.', '',
         '## Primary contrast, test F1', '']
    S += table('f1')
    S += ['']
    for p in pairs:
        S += [f'- {pname(p)}, {LABEL[rk]}: {differ_sentence(vsel(p, rk))}. Seed-level F1 differences not exactly equal: {int(sm(p, rk).seed_values_moved)} of {int(sm(p, rk).seed_values)} '
              f'({int(sm(p, rk)["seed_values_moved_by_more_than_1e-9"])} by more than 1e-9), the largest change {sm(p, rk).largest_abs_change_of_a_seed_value:.3f}. Largest change of a cell mean F1 difference: {sm(p, rk).largest_abs_change_of_a_cell_mean_difference:.4f}.' for rk in READINGS]
    S += ['', '## Primary contrast, test AUC', '']
    S += table('auc')
    S += ['']
    for p in pairs:
        S += [f'- {pname(p)}, {LABEL[rk]}: {differ_sentence(vsel(p, rk, metric="auc"))}. Seed-level AUC differences not exactly equal: {int(sm(p, rk, metric="auc").seed_values_moved)} of '
              f'{int(sm(p, rk, metric="auc").seed_values)} ({int(sm(p, rk, metric="auc")["seed_values_moved_by_more_than_1e-9"])} by more than 1e-9), the largest change {sm(p, rk, metric="auc").largest_abs_change_of_a_seed_value:.4f}. Largest change of a cell mean AUC difference: '
              f'{sm(p, rk, metric="auc").largest_abs_change_of_a_cell_mean_difference:.4f}.' for rk in READINGS]
    for p in pairs:
        S += ['', f'## Every contrast, primary arm, {pname(p)}: verdicts that differ (of 33)', '',
              '| contrast | F1: seeds 0 to 9 | F1: seeds 10 to 19 | F1: seeds 0 to 19 | AUC: seeds 0 to 9 | AUC: seeds 10 to 19 | AUC: seeds 0 to 19 |', '|---|---|---|---|---|---|---|']
        for c in contrasts:
            S.append(f'| {c} | ' + ' | '.join(str(int(sm(p, rk, c, metric).verdicts_that_differ)) for metric in ('f1', 'auc') for rk in READINGS) + ' |')
    S += ['', '## Transductive arm, primary contrast, test F1', '']
    S += table('f1', 'transductive')
    p = main
    S += ['', f'## Seed-level test F1 per model (primary arm, seeds 0 to 19, {pname(p)}): values that moved and largest change', '',
          '| model | values not exactly equal, of 660 | of which by more than 1e-9 | largest change | mean absolute change |', '|---|---|---|---|---|']
    x = SV[(SV.side_a == p[0]) & (SV.side_b == p[1]) & (SV.reading == 'C') & (SV.prep == PRIMARY) & (SV.what == 'model') & (SV.metric == 'f1')]
    S += [f'| {r.label} | {int(r.values_moved)} | {int(r["values_moved_by_more_than_1e-9"])} | {r.max_abs_change:.3f} | {r.mean_abs_change:.5f} |' for _, r in x.iterrows()]
    S += ['', '## The stored parts against the sides ((cell, seed) units equal in every column other than the two timing columns)', '',
          f'- Seeds 0 to 9 (stored run, CPU type not recorded): of {len(ma)} units, {match_counts(ma)}. By task: {task_types(ma)}.',
          f'- Seeds 10 to 19: of {len(mb)} units, {match_counts(mb)}. By task: {task_types(mb)}.', '',
          '## Stored tables against each side (primary contrast, primary arm, test F1): cells whose verdict differs', '']
    for rk in READINGS:
        parts = []
        for s in sides:
            d = stored_vs_side(rk, s)
            parts.append(f'{len(d)} of 33 against the side {s}' + (' (' + '; '.join(f'{ENC[m]} q = {q}: {a} stored, {b}' for m, q, a, b in d) + ')' if d else ''))
        S.append(f'- {LABEL[rk].capitalize()}: ' + '; '.join(parts) + '.')
    c = sm(main, 'C')
    S += ['', '## Draft sentence (to be placed by the owner; every number is in the tables above)', '',
          f'"The per-seed values depend on the CPU type through the numerical libraries (a PCA in float32). Computing the whole design on all 20 seeds once on nodes without AVX-512 and '
          f'once on AVX-512 nodes, {int(c["seed_values_moved_by_more_than_1e-9"])} of {int(c.seed_values)} seed-level F1 differences of the primary contrast moved (the largest by {c.largest_abs_change_of_a_seed_value:.3f}), '
          f'the mean F1 difference of a cell changed by at most {c.largest_abs_change_of_a_cell_mean_difference:.3f}, and {int(c.verdicts_that_differ)} of 33 verdicts differed '
          f'({c.counts_a} against {c.counts_b}; tie, lower, higher, not settled)."', '']
    open(os.path.join(out, 'paper_sentence.md'), 'w').write('\n'.join(S) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', default=WORK)
    ap.add_argument('--out', default=HERE)
    ap.add_argument('--dry-run-on-stored-parts', action='store_true',
                    help='test of the code only: both main sides are pointed at the stored part files; never used for a result')
    a = ap.parse_args()
    out = a.out
    os.makedirs(out, exist_ok=True)
    ctl = ['Controls of aggregate_cpu.py (written by the script)', '']
    if a.dry_run_on_stored_parts:
        assert os.path.abspath(out) != HERE, 'a dry run never writes into the results folder'
        SIDE_PARTS['haswell'] = SIDE_PARTS['cooperlake'] = [STORED_PARTS['A'], STORED_PARTS['B']]
        ctl.append('DRY RUN OF THE CODE ON THE STORED PARTS: both main sides read the stored part files; not a result.')
    nf = {s: len(files_of(SIDE_PARTS[s])) for s in ALL_SIDES}
    sides = [s for s in ALL_SIDES if nf[s] == 264]
    ctl.append('0. Part files per side (264 expected for a complete side): ' + ', '.join(f'{s} {nf[s]}' for s in ALL_SIDES)
               + '. Sides used: ' + ', '.join(sides) + '.')
    if len(sides) < 2:
        open(os.path.join(out, 'controls.txt'), 'w').write('\n'.join(ctl) + '\nStatus: INCOMPLETE (fewer than two complete sides)\n')
        sys.exit('fewer than two complete sides')
    pairs = list(itertools.combinations(sides, 2))
    T, TH, PS, rows = {}, {}, {}, {}
    for side in sides:
        for rk, seeds in READINGS.items():
            pd_ = os.path.join(a.work, f'parts_{side}_{rk}')
            link(pd_, SIDE_PARTS[side], CHUNKS[rk])
            od = os.path.join(a.work, f'{side}_{rk}')
            run_stored_main(pd_, od, seeds)
            for name in ('paired_tests', 'threshold'):
                shutil.copyfile(os.path.join(od, name + '.csv'), os.path.join(out, f'{name}_{side}_{rk}.csv'))
            T[(side, rk)] = pd.read_csv(os.path.join(od, 'paired_tests.csv'), dtype={'q_label': str})
            TH[(side, rk)] = pd.read_csv(os.path.join(od, 'threshold.csv'), dtype=str)
            df = pd.read_csv(os.path.join(od, 'scale_all.csv'), dtype={'q_label': str})
            rows[(side, rk)] = len(df)
            if sorted(df.seed.unique().tolist()) != seeds:
                sys.exit(f'{side} {rk}: seeds found {sorted(df.seed.unique().tolist())}: stop')
    side_df = {sd: read_parts(SIDE_PARTS[sd]) for sd in sides}          # exact values of every part file of a side
    for sd in sides:
        PS[sd] = agg.per_seed_table(side_df[sd]).set_index(['prep', 'model', 'q_label', 'seed']).sort_index()
    exp = {'A': 2640, 'B': 2640, 'C': 5280}
    complete = all(rows[(s, r)] == exp[r] for s in sides for r in READINGS)
    ctl.append('1. Rows per side and reading (2,640, 2,640 and 5,280 expected): ' + '; '.join(f'{s} {r} {rows[(s, r)]}' for s in sides for r in READINGS) + '.')

    # ---- control of the machinery: the stored parts through the same path reproduce the stored tables
    cd = os.path.join(a.work, 'stored_A_control')
    run_stored_main(STORED_PARTS['A'], cd, READINGS['A'])
    md5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()       # noqa: E731
    same = [fn for fn in ('scale_all.csv', 'paired_tests.csv', 'threshold.csv', 'pooled_tests.csv', 'tuning_summary.csv', 'prep_shift.csv')
            if md5(os.path.join(cd, fn)) == md5(os.path.join(STORED, fn))]
    ctl.append(f'2. The stored parts of seeds 0 to 9 through the same code path: {len(same)} of 6 stored tables reproduced byte for byte.')
    machinery_ok = len(same) == 6

    # ---- verdicts, pair by pair
    key = ['contrast', 'role', 'metric', 'prep', 'model', 'q_label']
    cols = ['n_seeds', 'mean_quantum', 'mean_classical', 'mean_diff', 'ci90_lo', 'ci90_hi', 'p_tost_holm', 'p_ttest_holm', 'verdict']
    vrows, srows = [], []
    for sa, sb in pairs:
        for rk, seeds in READINGS.items():
            x = T[(sa, rk)][key + cols].rename(columns={c: c + '_a' for c in cols})
            y = T[(sb, rk)][key + cols].rename(columns={c: c + '_b' for c in cols})
            j = x.merge(y, on=key, how='left', sort=False)
            j.insert(0, 'reading', rk)
            j.insert(0, 'side_b', sb)
            j.insert(0, 'side_a', sa)
            j['verdict_differs'] = (j.verdict_a.map(v4) != j.verdict_b.map(v4)).astype(int)
            j['mean_diff_change'] = j.mean_diff_b - j.mean_diff_a
            vrows.append(j)
            h, s = PS[sa], PS[sb].reindex(PS[sa].index)
            m = h.index.get_level_values('seed').isin(seeds)
            for prep in PREPS:
                mm = m & (h.index.get_level_values('prep') == prep)
                for stem, word in ARMS:
                    for metric in ('f1', 'auc'):
                        d = np.abs(h.loc[mm, f'{stem}_{metric}'].to_numpy(dtype=float) - s.loc[mm, f'{stem}_{metric}'].to_numpy(dtype=float))
                        srows.append({'side_a': sa, 'side_b': sb, 'reading': rk, 'prep': prep, 'what': 'model', 'name': stem, 'label': word, 'metric': metric,
                                      'values': int(mm.sum()), 'values_moved': int((d > 0).sum()), 'values_moved_by_more_than_1e-9': int((d > 1e-9).sum()),
                                      'max_abs_change': float(d.max()), 'mean_abs_change': float(d.mean())})
                for cname, qa, cb, _ in agg.CONTRASTS:
                    for metric in ('f1', 'auc'):
                        u = (h.loc[mm, f'{qa}_{metric}'] - h.loc[mm, f'{cb}_{metric}']).to_numpy(dtype=float)
                        w = (s.loc[mm, f'{qa}_{metric}'] - s.loc[mm, f'{cb}_{metric}']).to_numpy(dtype=float)
                        d = np.abs(u - w)
                        srows.append({'side_a': sa, 'side_b': sb, 'reading': rk, 'prep': prep, 'what': 'contrast', 'name': cname, 'label': cname, 'metric': metric,
                                      'values': int(mm.sum()), 'values_moved': int((d > 0).sum()), 'values_moved_by_more_than_1e-9': int((d > 1e-9).sum()),
                                      'max_abs_change': float(d.max()), 'mean_abs_change': float(d.mean())})
    V = pd.concat(vrows, ignore_index=True)
    V.to_csv(os.path.join(out, 'cpu_verdicts.csv'), index=False)
    SV = pd.DataFrame(srows)
    SV.to_csv(os.path.join(out, 'cpu_seed_values.csv'), index=False)
    sm = []
    for (sa, sb, rk, cname, metric, prep), t in V.groupby(['side_a', 'side_b', 'reading', 'contrast', 'metric', 'prep'], sort=False):
        sv = SV[(SV.side_a == sa) & (SV.side_b == sb) & (SV.reading == rk) & (SV.prep == prep) & (SV.what == 'contrast') & (SV.name == cname) & (SV.metric == metric)].iloc[0]
        dif = t[t.verdict_differs == 1]
        sm.append({'side_a': sa, 'side_b': sb, 'reading': rk, 'contrast': cname, 'metric': metric, 'prep': prep, 'cells': len(t), 'verdicts_that_differ': int(len(dif)),
                   'which': '; '.join(f'{r.model} q={r.q_label}: {v4(r.verdict_a)} / {v4(r.verdict_b)}' for _, r in dif.iterrows()),
                   'counts_a': cs(cnt(t.verdict_a)), 'counts_b': cs(cnt(t.verdict_b)),
                   'largest_abs_change_of_a_cell_mean_difference': float(t.mean_diff_change.abs().max()),
                   'cells_whose_mean_difference_moved': int((t.mean_diff_change != 0).sum()),
                   'seed_values': int(sv['values']), 'seed_values_moved': int(sv.values_moved),
                   'seed_values_moved_by_more_than_1e-9': int(sv['values_moved_by_more_than_1e-9']), 'largest_abs_change_of_a_seed_value': float(sv.max_abs_change)})
    SM = pd.DataFrame(sm)
    SM.to_csv(os.path.join(out, 'cpu_summary.csv'), index=False)

    # ---- every stored part against every side
    known = pd.read_csv(os.path.join(EXT, 'task_nodes.csv'))
    known = known[known['exit'].astype(str) == '0+0'].drop_duplicates('task', keep='last').set_index('task')
    mrows = []
    for rk in ('A', 'B'):
        st = read_parts([STORED_PARTS[rk]])
        eq = {sd: equal_units(st, side_df[sd][side_df[sd].seed.isin(READINGS[rk])]) for sd in sides}
        near = {sd: equal_units(st, side_df[sd][side_df[sd].seed.isin(READINGS[rk])], 1e-9) for sd in sides}
        for k in eq[sides[0]].index:
            hit = [sd for sd in sides if bool(eq[sd].get(k, False))]
            close = [sd for sd in sides if bool(near[sd].get(k, False))]
            task = PREPS.index(k[0]) * 33 + MODELS.index(k[1]) * 11 + Q_ORDER.index(k[2])
            mrows.append({'stored_run': 'seeds 0 to 9 (2026-11_scale_v3)' if rk == 'A' else 'seeds 10 to 19 (2026-11_scale_v3_seeds10to19)',
                          'task': task, 'prep': k[0], 'model': k[1], 'q_label': k[2], 'seed': k[3],
                          'equal_to': ('every side' if len(hit) == len(sides) else ' and '.join(hit)) if hit else
                                      ('no side exactly, ' + ' and '.join(close) + ' within 1e-9') if close else 'no side',
                          'cpu_logged_by_the_stored_job': str(known.cpu.get(task, 'not recorded')) if rk == 'B' else 'not recorded'})
    M = pd.DataFrame(mrows)
    M.to_csv(os.path.join(out, 'stored_match.csv'), index=False)
    MT = (M.groupby(['stored_run', 'task', 'prep', 'model', 'q_label', 'cpu_logged_by_the_stored_job'], sort=False)['equal_to']
          .agg(lambda x: ', '.join(f'{k}: {v} seeds' for k, v in x.value_counts().items())).rename('seeds_equal_to').reset_index())
    MT.to_csv(os.path.join(out, 'stored_match_tasks.csv'), index=False)
    ma_, mb_ = M[M.stored_run.str.startswith('seeds 0')], M[M.stored_run.str.startswith('seeds 10')]
    ctl.append('3. Stored (cell, seed) units against the sides, every column other than the two timing columns. Equal to no side exactly: '
               f'{int(ma_.equal_to.str.startswith("no side").sum())} of 660 at seeds 0 to 9, {int(mb_.equal_to.str.startswith("no side").sum())} of 660 at seeds 10 to 19; '
               f'of these, within 1e-9 of no side either: {int((ma_.equal_to == "no side").sum())} and {int((mb_.equal_to == "no side").sum())}.')
    status = ('COMPLETE' if complete and machinery_ok else
              'CONTROL FAILED (see controls.txt): not a reported result' if not machinery_ok else 'INCOMPLETE: not a reported result')
    ctl += ['', f'Status: {status}']
    open(os.path.join(out, 'controls.txt'), 'w').write('\n'.join(ctl) + '\n')
    print('\n'.join(ctl))
    write_texts(out, status, sides, pairs, T, TH, V, SV, SM, M)
    print(open(os.path.join(out, 'paper_sentence.md')).read())
    if not machinery_ok:
        sys.exit(1)


if __name__ == '__main__':
    main()
