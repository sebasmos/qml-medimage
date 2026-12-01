#!/usr/bin/env python
"""
aggregate_wide.py: results/2026-11_scale_v3_widegrid (scale v3 with wider tuning grids, post hoc).

Reads the two kinds of part files of run_wide.py (the stored design, computed by the stored run.py, and
the long table of grid points) and applies, by rule, what RUNBOOK.md fixes:

  1. the staged widening per cell family (a tuned model on one encoder, 11 q x 20 seeds = 220 fits): an
     end of the grid is extended by one ladder step when it is selected in more than 10 percent of the
     fits and the mean inner-CV F1 is not flat (within 0.002) across the last two grid values; at most
     three stages; selection by inner-CV F1 on training rows only;
  2. the pick of every fit at every stage;
  3. the verdicts of the stored rule (paired t interval, two one-sided tests at margin 0.03, Holm over the
     11 q of an encoder; functions of the stored aggregate.py, imported from its file) for the jointly
     tuned contrast and for the primary contrast with the widened RBF, on test F1 and test AUC, for seeds
     0 to 9, 10 to 19 and 0 to 19, at every stage.

Writes wide_rule.csv, picks_by_stage.csv, selection_shares.csv, paired_tests_wide.csv, counts_wide.csv,
controls.txt, README.md and paper_sentence.md.  Reads per-seed aggregate rows only.

  python results/2026-11_scale_v3_widegrid/aggregate_wide.py [--parts DIR] [--out DIR] [--allow-incomplete]
"""
import argparse
import glob
import hashlib
import importlib.util
import os
import sys

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
STORED = os.path.join(RES, '2026-11_scale_v3')
EXT = os.path.join(RES, '2026-11_scale_v3_seeds10to19')
PARTS = '/orcd/pool/005/sebasmos/qsc3_scale_v3_widegrid/parts'
AGG_MD5 = '26cd954e95861192e87ea60a0b74f0da'
_p = os.path.join(STORED, 'aggregate.py')
if hashlib.md5(open(_p, 'rb').read()).hexdigest() != AGG_MD5:
    sys.exit('stored aggregate.py differs from its checksum: stop')
_spec = importlib.util.spec_from_file_location('stored_aggregate', _p)
agg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(agg)
MODELS, Q_ORDER, ENC, MARGIN = agg.MODELS, agg.Q_ORDER, agg.ENC, agg.MARGIN

PREP = 'train_only'
FAMILIES = ['Q', 'RBFW', 'RBFCV']
FAMNAME = {'Q': 'quantum kernel SVM, jointly tuned (Q_sel)', 'RBFW': 'wide RBF (RBF_wide)', 'RBFCV': 'tuned RBF of the primary contrast (RBF_cv)'}
BWWORD = {'Q': 'bandwidth factor beta', 'RBFW': 'gamma multiplier', 'RBFCV': 'gamma'}
C_STORED = [0.01, 0.1, 1.0, 10.0, 100.0]
C_LADDER = [1000.0, 10000.0, 100000.0]
BW_LADDER = {'Q': [0.125, 0.0625, 0.03125], 'RBFW': [0.003, 0.001, 0.0003], 'RBFCV': [0.001, 0.0001, 0.00001]}
STAGE0_BW = {'Q': ['1', '1/2', '1/4', '1/sqrt(q/16)'], 'RBFW': ['0.01', '0.03', '0.1', '0.3', '1', '3', '10'],
             'RBFCV': ['scale', '0.01', '0.1', '1']}
QFIX = {'1': 1.0, '1/2': 0.5, '1/4': 0.25, '1/8': 0.125, '1/16': 0.0625, '1/32': 0.03125}
TOL, SHARE, MAX_STAGE = 0.002, 0.10, 3
FULL = 9          # stage label of the sensitivity added after the results were seen: every ladder value for every family (RUNBOOK.md, amendment 3)
READINGS = {'A': list(range(10)), 'B': list(range(10, 20)), 'C': list(range(20))}
LABEL = {'A': 'seeds 0 to 9', 'B': 'seeds 10 to 19', 'C': 'seeds 0 to 19'}
CONTRASTS = {'S3w': ('jointly tuned: Q_sel minus RBF_wide', 'S3_Qsel_minus_RBFwide'),
             'C2w': ('primary: Q_cv with the rule minus RBF_cv', 'C2_primary_Qcv_rule_minus_RBFcv')}
N_POINTS = 4 * 8 + 3 * 8 + 10 * 8 + 7 * 8          # grid points per fit over the three models


def axis_value(family, name):
    """Position of a grid point on the fixed bandwidth axis; NaN for the data-dependent point (rule beta, gamma scale)."""
    if family == 'Q':
        return QFIX.get(name, np.nan)
    return np.nan if name == 'scale' else float(name)


def prepare_points(W):
    W = W.copy()
    W['axis'] = [axis_value(f, n) for f, n in zip(W.family, W.bw_name)]
    W['bl'] = [0 if (np.isnan(a) or a not in BW_LADDER[f]) else BW_LADDER[f].index(a) + 1 for f, a in zip(W.family, W.axis)]
    W['cl'] = [0 if c in C_STORED else C_LADDER.index(c) + 1 for c in W.C]
    ci = W.C.map({c: i for i, c in enumerate(C_STORED + C_LADDER)})
    bi = np.array([STAGE0_BW[f].index(n) if n in STAGE0_BW[f] else 99 for f, n in zip(W.family, W.bw_name)])
    # order of the stored code among stored grid points: Q and RBFW bandwidth first then C; RBFCV C first then gamma (GridSearchCV)
    W['ord0'] = np.where(W.family == 'RBFCV', ci * 100 + bi, bi * 100 + ci)
    return W


def pick(cand):
    """Highest inner-CV F1 per fit; ties to the point that entered earlier, then stored order, then larger bandwidth, then smaller C."""
    c = cand.assign(k1=np.where(cand.entry == 0, cand.ord0, 0), k2=np.where(cand.entry == 0, 0.0, -cand.bw_value))
    c = c.sort_values(['q_label', 'seed', 'cv_f1', 'entry', 'k1', 'k2', 'C'], ascending=[True, True, False, True, True, True, True], kind='mergesort')
    return c.groupby(['q_label', 'seed'], sort=False).head(1).set_index(['q_label', 'seed'])


def end_stats(grid, p):
    """Shares of the picks at the ends of the grid and flatness of the mean inner-CV F1 across the last two values."""
    fit = ['q_label', 'seed']
    lo, hi = grid.groupby(fit).bw_value.min(), grid.groupby(fit).bw_value.max()
    cmax = grid.C.max()
    s = {'fits': len(p), 'share_bw_low': float((p.bw_value.values == lo.reindex(p.index).values).mean()),
         'share_bw_high': float((p.bw_value.values == hi.reindex(p.index).values).mean()),
         'share_C_high': float((p.C == cmax).mean()), 'share_C_low': float((p.C == 0.01).mean()), 'C_max': cmax}
    ax = sorted(grid.axis.dropna().unique())
    prof = lambda sub: float(sub.groupby(fit).cv_f1.max().mean())      # noqa: E731
    s['bw_last'], s['bw_prev'] = ax[0], ax[1]
    s['cv_bw_last'], s['cv_bw_prev'] = prof(grid[grid.axis == ax[0]]), prof(grid[grid.axis == ax[1]])
    cs = sorted(grid.C.unique())
    s['C_last'], s['C_prev'] = cs[-1], cs[-2]
    s['cv_C_last'], s['cv_C_prev'] = prof(grid[grid.C == cs[-1]]), prof(grid[grid.C == cs[-2]])
    s['flat_bw'] = bool(abs(s['cv_bw_last'] - s['cv_bw_prev']) <= TOL)
    s['flat_C'] = bool(abs(s['cv_C_last'] - s['cv_C_prev']) <= TOL)
    s['hit_bw_low'] = bool(s['share_bw_low'] > SHARE and not s['flat_bw'])
    s['hit_C_high'] = bool(s['share_C_high'] > SHARE and not s['flat_C'])
    return s


def staged(Wf):
    """The rule for one family: returns the rounds (list of dicts), the picks per stage and the final stage."""
    Wf = Wf.copy()
    Wf['entry'] = np.where((Wf.bl == 0) & (Wf.cl == 0), 0.0, np.inf)
    kb = kc = 0
    rounds, picks = [], {}
    for t in range(MAX_STAGE + 1):
        grid = Wf[Wf.entry <= t]
        p = pick(grid)
        picks[t] = p
        s = end_stats(grid, p)
        s.update({'stage': t, 'bw_steps': kb, 'C_steps': kc, 'grid_points_per_fit': int(len(grid) / max(len(p), 1))})
        eb, ec = s['hit_bw_low'] and kb < 3, s['hit_C_high'] and kc < 3
        s['next'] = ('none: rule met' if not (s['hit_bw_low'] or s['hit_C_high']) else
                     'none: end still hit after stage three' if t == MAX_STAGE else
                     ' and '.join(x for x, y in (('bandwidth one step lower', eb), ('C one step higher', ec)) if y))
        rounds.append(s)
        if t == MAX_STAGE or not (eb or ec):
            break
        kb, kc = kb + int(eb), kc + int(ec)
        Wf.loc[(Wf.bl <= kb) & (Wf.cl <= kc) & np.isinf(Wf.entry), 'entry'] = t + 1
    K = rounds[-1]['stage']
    for t in range(K + 1, MAX_STAGE + 1):
        picks[t] = picks[K]                       # a family that stopped stays at its last stage
    return rounds, picks, K


def verdict_rows(q, c, contrast, stage, cells_models):
    """Stored rule per reading and encoder.  q, c: frames indexed by (model, q_label, seed) with f1, auc, degenerate."""
    rows = []
    for metric in ('f1', 'auc'):
        for rk, seeds in READINGS.items():
            for m in cells_models:
                block = []
                for ql in Q_ORDER:
                    try:
                        a, b = q.loc[(m, ql)], c.loc[(m, ql)]
                    except KeyError:
                        continue
                    a, b = a[a.index.isin(seeds)], b[b.index.isin(seeds)]
                    idx = a.index.intersection(b.index)
                    if not len(idx):
                        continue
                    a, b = a.loc[idx], b.loc[idx]
                    r = {'contrast': contrast, 'metric': metric, 'reading': rk, 'stage': stage, 'model': m, 'q_label': ql,
                         'mean_quantum': float(a[metric].mean()), 'mean_classical': float(b[metric].mean()),
                         'n_degenerate_quantum': int(a.degenerate.sum()), 'n_degenerate_classical': int(b.degenerate.sum()),
                         'n_seeds_quantum_lower': int(((a[metric] - b[metric]) < 0).sum())}
                    r.update(agg.paired_stats((a[metric] - b[metric]).to_numpy()))
                    block.append(r)
                if not block:
                    continue
                ht, hp = agg.holm([r['p_tost'] for r in block]), agg.holm([r['p_ttest'] for r in block])
                for r, x, y in zip(block, ht, hp):
                    r['p_tost_holm'], r['p_ttest_holm'] = x, y
                    r['verdict'] = agg.verdict(r)
                    rows.append(r)
    return rows


def v4(v):
    v = str(v)
    return 'PARITY' if v.startswith('PARITY') else v


def cnt(t):
    v = t.verdict.map(v4)
    return (int((v == 'PARITY').sum()), int((v == 'QUANTUM LOWER').sum()), int((v == 'QUANTUM HIGHER').sum()), int((v == 'NOT SHOWN').sum()))


def cs(c):
    return ' / '.join(str(x) for x in c)


def frame(p, f1='test_f1', auc='test_auc'):
    out = p[[f1, auc]].rename(columns={f1: 'f1', auc: 'auc'}).copy()
    out['degenerate'] = p['degenerate'].astype(int)
    return out.sort_index()


def outcome_words(c0, c1, changed):
    """The wording fixed in RUNBOOK.md for the change of the verdict counts from stage 0 to the final stage."""
    if c0 == c1 and not changed:
        return 'verdict counts unchanged'
    w = []
    if c1[0] > c0[0]:
        w.append('moved toward tie')
    if c1[1] > c0[1]:
        w.append('moved toward quantum lower')
    if c1[2] > c0[2]:
        w.append('moved toward quantum higher')
    if c1[3] > c0[3]:
        w.append('moved toward not settled')
    if not w:
        w.append('verdict counts unchanged, cells exchanged verdicts')
    return ', '.join(w)


def stored_tables():
    """Verdict rows of the two contrasts as reported in the stored folders (stored grids, mixed CPU types)."""
    t = {'A': pd.read_csv(os.path.join(STORED, 'paired_tests.csv'), dtype={'q_label': str}),
         'B': pd.read_csv(os.path.join(EXT, 'paired_tests_s10to19.csv'), dtype={'q_label': str}),
         'C': pd.read_csv(os.path.join(EXT, 'paired_tests_s0to19.csv'), dtype={'q_label': str})}
    return {k: v[v.prep == PREP] for k, v in t.items()}


def control_verdict_code():
    """verdict_rows() fed with the stored per-seed rows must reproduce the stored verdict tables."""
    dfa = pd.read_csv(os.path.join(STORED, 'scale_all.csv'), dtype={'q_label': str})
    dfb = pd.read_csv(os.path.join(EXT, 'scale_all_s10to19.csv'), dtype={'q_label': str})
    df = pd.concat([dfa, dfb], ignore_index=True)
    ps = agg.per_seed_table(df[df.prep == PREP]).set_index(['model', 'q_label', 'seed']).sort_index()
    st = stored_tables()
    bad = n = 0
    worst = 0.0
    for key, (qa, cb) in (('S3w', ('q_sel', 'rbfwide')), ('C2w', ('q_cv_rule', 'rbfcv'))):
        mk = lambda s: ps[[f'{s}_f1', f'{s}_auc', f'{s}_degenerate']].rename(columns={f'{s}_f1': 'f1', f'{s}_auc': 'auc', f'{s}_degenerate': 'degenerate'})  # noqa: E731
        mine = pd.DataFrame(verdict_rows(mk(qa), mk(cb), key, 0, MODELS))
        for rk in READINGS:
            ref = st[rk][st[rk].contrast == CONTRASTS[key][1]].set_index(['metric', 'model', 'q_label'])
            for _, r in mine[mine.reading == rk].iterrows():
                x = ref.loc[(r.metric, r.model, r.q_label)]
                n += 1
                bad += int(v4(x.verdict) != v4(r.verdict))
                worst = max(worst, abs(x.mean_diff - r.mean_diff), abs(x.p_tost_holm - r.p_tost_holm), abs(x.p_ttest_holm - r.p_ttest_holm))
    return n, bad, worst


# ----------------------------------------------------------------------------- texts
def sel(T, contrast, metric, reading, stage, model=None):
    t = T[(T.contrast == contrast) & (T.metric == metric) & (T.reading == reading) & (T.stage == stage)]
    return t if model is None else t[t.model == model]


def changed_cells(T, contrast, metric, reading):
    a = sel(T, contrast, metric, reading, 0).set_index(['model', 'q_label'])
    b = sel(T, contrast, metric, reading, MAX_STAGE).set_index(['model', 'q_label'])
    out = []
    for k in a.index:
        if v4(a.loc[k].verdict) != v4(b.loc[k].verdict):
            out.append((k[0], k[1], v4(a.loc[k].verdict), float(a.loc[k].mean_diff), v4(b.loc[k].verdict), float(b.loc[k].mean_diff)))
    return out


def rule_summary(rule, K, f, m):
    """One sentence on how the rule ended for a family."""
    r = rule[(rule.family == f) & (rule.model == m)].sort_values('stage')
    last = r.iloc[-1]
    path = ', '.join(f'stage {int(x.stage)}: {x["next"]}' for _, x in r.iterrows())
    if 'still hit' in last['next']:
        ends = []
        if last.hit_bw_low:
            ends.append(f'the lower end of the {BWWORD[f]} is selected in {100 * last.share_bw_low:.0f} percent of the fits and the mean inner-CV F1 changes by '
                        f'{last.cv_bw_last - last.cv_bw_prev:+.4f} between the last two values')
        if last.hit_C_high:
            ends.append(f'the upper end of C is selected in {100 * last.share_C_high:.0f} percent of the fits and the mean inner-CV F1 changes by '
                        f'{last.cv_C_last - last.cv_C_prev:+.4f} between the last two values')
        how = 'END STILL HIT after stage three: ' + '; '.join(ends)
    else:
        why = []
        for word, share, flat in ((f'lower end of the {BWWORD[f]}', last.share_bw_low, last.flat_bw), ('upper end of C', last.share_C_high, last.flat_C)):
            why.append(f'{word} selected in {100 * share:.0f} percent of the fits' + (' (above 10 percent, but the mean inner-CV F1 is flat across the last two values)' if share > SHARE and flat else ''))
        how = f'rule met at stage {int(last.stage)}: ' + '; '.join(why)
    return how, path


def write_texts(out, status, rule, K, P, T, counts, models, bad, vcheck, full_ends):
    H3 = '| | stored tables (stored grids, as reported) | stage 0 of this run (stored grids) | final stage of the rule |'
    still = [(f, m) for f in FAMILIES for m in models if 'still hit' in rule[(rule.family == f) & (rule.model == m)].sort_values('stage').iloc[-1]['next']]
    monitored = rule[(rule.share_bw_high > SHARE) | (rule.share_C_low > SHARE)]

    def crow(key, metric, rk, m='all'):
        r = counts[(counts.contrast == key) & (counts.metric == metric) & (counts.reading == rk) & (counts.encoder == m)].iloc[0]
        g = lambda p: (int(r[f'{p}_tie']), int(r[f'{p}_lower']), int(r[f'{p}_higher']), int(r[f'{p}_not_settled']))   # noqa: E731
        return g('stored'), g('stage0'), g(f'stage{MAX_STAGE}'), g('full_ladder')

    def words(key, metric, rk):
        _, c0, c1, _ = crow(key, metric, rk)
        return outcome_words(c0, c1, changed_cells(T, key, metric, rk))

    def mean33(key, rk, stage, metric='f1'):
        return float(sel(T, key, metric, rk, stage).mean_diff.mean())

    def table(key, metric):
        L = [H3.replace('| |', '| reading |'), '|---|---|---|---|']
        for rk in READINGS:
            s, c0, c1, _ = crow(key, metric, rk)
            L.append(f'| {LABEL[rk]}' + (' (post hoc pooled)' if rk == 'C' else '') + f' | {cs(s)} | {cs(c0)} | {cs(c1)} |')
        return L

    def full_section(head):
        """Sensitivity added after the results were seen (RUNBOOK.md, amendment 3): every ladder value for every family."""
        X = [head, '',
             'Not part of the rule and not in the runbook as first committed: added on 20 Nov 2026 after the results above were seen, because the rule left ladder values',
             'unused (it stops a family when an end is flat, and it ended at the cap of three stages for one family). Here every tuned model may pick any value of its',
             'whole ladder (bandwidth down to the third step, C up to 10^5), again by inner-CV F1 on training rows only. Counts tie / quantum lower / quantum higher / not settled:', '',
             '| contrast | metric | reading | final stage of the rule | every ladder value | cells whose verdict differs |', '|---|---|---|---|---|---|']
        for key in CONTRASTS:
            for metric in ('f1', 'auc'):
                for rk in READINGS:
                    _, _, c1, c9 = crow(key, metric, rk)
                    a = sel(T, key, metric, rk, MAX_STAGE).set_index(['model', 'q_label']).verdict.map(v4)
                    b = sel(T, key, metric, rk, FULL).set_index(['model', 'q_label']).verdict.map(v4).reindex(a.index)
                    d = [f'{ENC[m]} q = {q} {a[(m, q)]} to {b[(m, q)]}' for (m, q) in a.index if a[(m, q)] != b[(m, q)]]
                    X.append(f'| {CONTRASTS[key][0]} | {"F1" if metric == "f1" else "AUC"} | {LABEL[rk]} | {cs(c1)} | {cs(c9)} | {"; ".join(d) if d else "none"} |')
        X += ['', 'Ends of the whole ladder (share of the 220 fits of a family whose pick is at the end; change of the mean inner-CV F1 between the last two values):', '',
              '| model | encoder | lowest bandwidth value: share, CV change | C = 10^5: share, CV change |', '|---|---|---|---|']
        for _, r in full_ends.iterrows():
            X.append(f'| {FAMNAME[r.family]} | {ENC[r.model]} | {r.share_bw_low:.3f}, {r.cv_bw_last - r.cv_bw_prev:+.4f} | {r.share_C_high:.3f}, {r.cv_C_last - r.cv_C_prev:+.4f} |')
        X += ['', 'Mean F1 difference over the 33 cells with every ladder value: ' + '; '.join(
            f'{("jointly tuned" if key == "S3w" else "primary with the widened RBF")}, {LABEL[rk]} {float(sel(T, key, "f1", rk, FULL).mean_diff.mean()):+.4f}' for key in CONTRASTS for rk in READINGS) + '.', '']
        return X

    def gains(f, metric='test_f1'):
        """Mean over the fits of a family's pick at stage 0 and at the final stage, per encoder."""
        o = []
        for m in models:
            x = P[(P.family == f) & (P.model == m)]
            o.append((m, float(x[x.stage == 0][metric].mean()), float(x[x.stage == MAX_STAGE][metric].mean())))
        return o

    def moved(f):
        x = P[P.family == f]
        a = x[x.stage == 0].set_index(['model', 'q_label', 'seed'])
        b = x[x.stage == MAX_STAGE].set_index(['model', 'q_label', 'seed']).reindex(a.index)
        return int(((a.bw_name != b.bw_name) | (a.C != b.C)).sum()), len(a)

    L = ['# Scale v3 with wider tuning grids (experiment X5, post hoc)', '',
         f'Status of the aggregate: **{status}**. This file is written by `aggregate_wide.py` from the tables, by the rule and the',
         'wording fixed in `RUNBOOK.md` before the production. The verdict statistics are those of the stored',
         '`../2026-11_scale_v3/aggregate.py` (functions imported from its file).', '',
         'What was run: the primary preprocessing arm of scale v3 (33 cells: 3 encoders x 11 qubit counts) on all 20 seeds, with the stored',
         'design computed again by the stored `run.py` and, beside it, every tuned model on a ladder of grid values beyond the ends of its',
         'stored grid that are selected often. An end is extended one step per stage, per cell family (a tuned model on one encoder, 220',
         'fits), while it is selected in more than 10 percent of the fits and the mean inner-CV F1 is not flat (within 0.002) across the last',
         'two grid values; three stages at most. Selection uses inner-CV F1 on training rows only; no grid was chosen from a test score.', '',
         'This run is post hoc and a further look at the same 20 seeds: it was specified on 20 Nov 2026 after the results on the stored grids',
         'were known for both halves and pooled. The stored results stay as reported; nothing here replaces them. "Stage 0 of this run" is the',
         'stored grid computed again in this run, under one fixed family of linear algebra kernels, so it can differ in a few values from the',
         'stored tables, which were computed on nodes of mixed CPU types (`../2026-11_scale_v3_cpu_check`). The effect of the wider grids is',
         'read as the final stage against stage 0 of this run.', '',
         '## Verdict in plain words (primary arm; counts are tie / quantum lower / quantum higher / not settled over 33 cells)', '',
         '**Jointly tuned contrast** (quantum kernel SVM with bandwidth factor and C chosen by inner CV, minus the wide RBF SVM), test F1:', '']
    L += table('S3w', 'f1')
    L += ['', '**Primary contrast with the widened RBF** (quantum kernel SVM with the bandwidth rule and C by inner CV, on its stored grid, minus the tuned',
          'RBF SVM of the band tables on the wider grid), test F1:', '']
    L += table('C2w', 'f1')
    L += ['']
    for key in CONTRASTS:
        name = 'Jointly tuned contrast' if key == 'S3w' else 'Primary contrast with the widened RBF'
        parts = []
        for rk in READINGS:
            _, c0, c1, _ = crow(key, 'f1', rk)
            ch = changed_cells(T, key, 'f1', rk)
            parts.append(f'{LABEL[rk]}: {words(key, "f1", rk)} ({cs(c0)} at stage 0, {cs(c1)} at the final stage; {len(ch)} of 33 cells change their verdict; '
                         f'mean F1 difference over the 33 cells {mean33(key, rk, 0):+.4f} at stage 0 and {mean33(key, rk, MAX_STAGE):+.4f} at the final stage)')
        L.append(f'- **{name}, by the wording fixed in the runbook.** ' + '. '.join(p[0].upper() + p[1:] for p in parts) + '.')
    nh = T[(T.stage == MAX_STAGE) & (T.verdict == 'QUANTUM HIGHER')]
    if len(nh):
        L.append('- **QUANTUM HIGHER verdicts at the final stage** (each an observed difference on one dataset with tuned grids on both sides; not called an advantage): '
                 + '; '.join(f'{r.contrast} {r.metric} {LABEL[r.reading]} {ENC[r.model]} q = {r.q_label} ({r.mean_diff:+.3f})' for _, r in nh.iterrows()) + '.')
    else:
        L.append('- **No QUANTUM HIGHER verdict** at the final stage, in either contrast, on F1 or AUC, in any reading.')
    for metric in ('auc',):
        parts = []
        for key in CONTRASTS:
            x = '; '.join(f'{LABEL[rk]} {cs(crow(key, metric, rk)[1])} at stage 0 and {cs(crow(key, metric, rk)[2])} at the final stage' for rk in READINGS)
            parts.append(('jointly tuned: ' if key == 'S3w' else 'primary with the widened RBF: ') + x)
        L.append('- **Test AUC, same contrasts.** ' + '. '.join(p[0].upper() + p[1:] for p in parts) + '.')
    L.append('- **How the rule ended, per cell family.**')
    for f in FAMILIES:
        for m in models:
            how, path = rule_summary(rule, K, f, m)
            L.append(f'  - {FAMNAME[f]}, {ENC[m]}: final stage {K[(f, m)]}; {how}.')
    if still:
        L.append('- **Ends still hit after stage three** (wording of the runbook): after three extension stages the tuning of '
                 + '; '.join(f'{FAMNAME[f]} on {ENC[m]}' for f, m in still)
                 + ' is not shown to be interior. The verdicts that involve these families are reported with this caveat and are not called final.')
    else:
        L.append('- **No end is still hit after the last stage**: for every family the rule was met.')
    if len(monitored):
        L.append('- **Ends without a ladder that are selected in more than 10 percent of the fits** (upper end of the bandwidth, lower end of C; not extended in this run): '
                 + '; '.join(f'{FAMNAME[r.family]} on {ENC[r.model]} at stage {int(r.stage)} (upper bandwidth end {100 * r.share_bw_high:.0f} percent, lower C end {100 * r.share_C_low:.0f} percent)'
                             for _, r in monitored.iterrows()) + '.')
    else:
        L.append('- The ends without a ladder (upper end of the bandwidth, lower end of C) are selected in at most 10 percent of the fits of every family at every stage.')
    for f in FAMILIES:
        g = gains(f)
        mv, n = moved(f)
        L.append(f'- **{FAMNAME[f]}: what the wider grid changes.** The pick differs from the stored-grid pick in {mv} of {n} fits. Mean test F1 over the 220 fits, stage 0 and final stage: '
                 + '; '.join(f'{ENC[m]} {a:.4f} and {b:.4f} ({b - a:+.4f})' for m, a, b in g) + '. Mean inner-CV F1: '
                 + '; '.join(f'{ENC[m]} {a:.4f} and {b:.4f} ({b - a:+.4f})' for m, a, b in gains(f, 'cv_f1')) + '.')
    L += ['', '## The rule, stage by stage (`wide_rule.csv`)', '',
          'Share: share of the 220 fits of the family whose pick is at that end of the grid of the stage. CV change: mean inner-CV F1 at the last grid value',
          'minus the value before it (each taken at the best value of the other hyperparameter). An end is extended when its share is above 0.10 and the',
          'absolute CV change is above 0.002.', '',
          '| model | encoder | stage | bandwidth steps, C steps | lower bandwidth end: share, last two values, CV change | upper C end: share, last two values, CV change | next |',
          '|---|---|---|---|---|---|---|']
    for f in FAMILIES:
        for m in models:
            for _, r in rule[(rule.family == f) & (rule.model == m)].sort_values('stage').iterrows():
                L.append(f'| {FAMNAME[f]} | {ENC[m]} | {int(r.stage)} | {int(r.bw_steps)}, {int(r.C_steps)} | {r.share_bw_low:.3f}; {r.bw_last:g} and {r.bw_prev:g}; {r.cv_bw_last - r.cv_bw_prev:+.4f} | '
                         f'{r.share_C_high:.3f}; {r.C_last:g} and {r.C_prev:g}; {r.cv_C_last - r.cv_C_prev:+.4f} | {r["next"]} |')
    L += ['', '## Cells whose verdict changes between stage 0 and the final stage', '']
    for key in CONTRASTS:
        for metric in ('f1', 'auc'):
            L += [f'{CONTRASTS[key][0]}, test {"F1" if metric == "f1" else "AUC"}:', '',
                  '| reading | encoder | q | stage 0 | final stage |', '|---|---|---|---|---|']
            n = 0
            for rk in READINGS:
                for m, q, va, da, vb, db in changed_cells(T, key, metric, rk):
                    L.append(f'| {LABEL[rk]} | {ENC[m]} | {q} | {va} ({da:+.3f}) | {vb} ({db:+.3f}) |')
                    n += 1
            if not n:
                L.append('| none | - | - | - | - |')
            L.append('')
    L += ['## Verdicts per q at the final stage (mean difference, 90 percent interval, verdict; Holm over the 11 q of an encoder inside each reading)', '']
    for key in CONTRASTS:
        L += [f'{CONTRASTS[key][0]}, test F1:', '', '| encoder | q | seeds 0 to 9 | seeds 10 to 19 | seeds 0 to 19 (post hoc pooled) | stage 0, seeds 0 to 19 |', '|---|---|---|---|---|---|']
        for m in models:
            for q in Q_ORDER:
                cells = []
                for rk, stg in (('A', MAX_STAGE), ('B', MAX_STAGE), ('C', MAX_STAGE), ('C', 0)):
                    r = sel(T, key, 'f1', rk, stg, m)
                    r = r[r.q_label == q].iloc[0]
                    cells.append(f'{r.mean_diff:+.3f} [{r.ci90_lo:+.3f}, {r.ci90_hi:+.3f}] {r.verdict}')
                L.append(f'| {ENC[m]} | {q} | ' + ' | '.join(cells) + ' |')
        L.append('')
    L += ['## Verdict counts at every stage (test F1; a family that stopped stays at its last stage)', '',
          '| contrast | reading | stored tables | stage 0 | stage 1 | stage 2 | stage 3 |', '|---|---|---|---|---|---|---|']
    for key in CONTRASTS:
        for rk in READINGS:
            r = counts[(counts.contrast == key) & (counts.metric == 'f1') & (counts.reading == rk) & (counts.encoder == 'all')].iloc[0]
            g = lambda p: cs((int(r[f'{p}_tie']), int(r[f'{p}_lower']), int(r[f'{p}_higher']), int(r[f'{p}_not_settled'])))   # noqa: E731
            L.append(f'| {CONTRASTS[key][0]} | {LABEL[rk]} | {g("stored")} | ' + ' | '.join(g(f'stage{t}') for t in range(MAX_STAGE + 1)) + ' |')
    L += ['']
    L += full_section('## Sensitivity added after the results were seen: every ladder value for every family (not part of the rule)')
    L += ['## Limits', '',
          '- Post hoc, and a further look at the same 20 seeds: the grids were widened after the results on the stored grids were known. The stored verdicts stay the reported result; no adjustment is made for the repeated looks.',
          '- The ladders, the 10 percent rule, the flatness tolerance and the cap of three stages were fixed before the production. All ladder values were computed in one production pass and the rule was applied afterwards by this script; a pick at stage k uses only the grid of stage k.',
          '- Only the ends that were selected often on the stored grids have a ladder: the lower end of the bandwidth (quantum bandwidth factor, RBF gamma) and the upper end of C. The tuned linear SVM, whose C is at an end in many fits, is in neither contrast and was not widened.',
          '- The quantum arm of the primary contrast (bandwidth rule, C by inner CV) is on its stored grid: its C is at an end in under 1 percent of the fits.',
          '- This run fixes one family of linear algebra kernels for every task, so its stage 0 is not identical to the stored tables (mixed CPU types). See `../2026-11_scale_v3_cpu_check` for the size of that effect.',
          '- One dataset, one label, 20 splits of one cohort (not independent replicates); exact simulation, no shot or device noise; primary preprocessing arm only.',
          '- NOT SHOWN means the seeds of the reading do not settle the cell; it is neither a tie nor a loss.', '',
          '## Files', '',
          '| file | content |', '|---|---|',
          '| `RUNBOOK.md` | status (post hoc), what was known, ladders, stopping rule, wording per outcome, checks before production; dated amendments |',
          '| `grid_ends.py`, `grid_ends.csv` | before the runbook: how often each tuned model selects an end of its stored grid, seeds 0 to 9, 10 to 19 and 0 to 19 |',
          '| `probe.py`, `probe_timing.csv` | before the runbook: seconds per SVM fit at C above the stored grid (no score computed) |',
          '| `run_wide.py`, `run_wide.sbatch` | runner (calls the stored `run.py` for the stored design, adds the ladder) and SLURM array |',
          '| `aggregate_wide.py`, `agg_wide.sbatch` | the rule, the picks, the verdicts; writes every table below, `controls.txt`, this README and `paper_sentence.md` |',
          '| `wide_rule.csv` | per family and stage: end shares, flatness, decision of the rule |',
          '| `picks_by_stage.csv` | per fit, model and stage: selected values, inner-CV F1, test F1 and AUC of the pick (per-seed aggregates) |',
          '| `selection_shares.csv` | per family and stage: share of the fits at each grid point |',
          '| `paired_tests_wide.csv` | both contrasts, F1 and AUC, three readings, every stage: paired differences, intervals, p values, Holm, verdict |',
          '| `counts_wide.csv` | verdict counts per contrast, metric, reading and encoder: stored tables, every stage, and every ladder value |',
          '| `full_ladder_ends.csv` | sensitivity added after the results were seen: end shares when every ladder value is available (stage label 9 in the other tables) |',
          '| `recount_wide.py`, `recount_wide.txt` | independent recount of the rule, the picks and the verdicts from the part files |',
          '| `task_nodes.csv` | node, CPU model and OpenBLAS kernel of every production task |',
          '| `paper_sentence.md` | the numbers the paper needs |',
          '| `REPRODUCE.md`, `jobs_submitted.txt`, `checksums.md5` | how to rerun, job ids, checksums |', '',
          'Part files (the stored design and the table of grid points per seed) are on the cluster only: `/orcd/pool/005/sebasmos/qsc3_scale_v3_widegrid/parts`.']
    open(os.path.join(out, 'README.md'), 'w').write('\n'.join(L) + '\n')

    # ---- paper_sentence.md
    S = ['# Numbers for the paper: scale v3 with wider tuning grids (post hoc)', '',
         f'Status of the aggregate: **{status}**. Written by `aggregate_wide.py`. Aggregates only. Post hoc and a further look at the same 20 seeds;',
         'the stored verdicts stay the reported result. Counts are tie / quantum lower / quantum higher / not settled over the 33 cells of the primary',
         'arm, by the unchanged rule (paired t interval, two one-sided tests at margin 0.03, Holm over the 11 q of an encoder). "Stage 0" is the stored',
         'grid computed again in this run; "final stage" is where the widening rule stopped (at most three stages).', '']
    for key in CONTRASTS:
        title = ('Jointly tuned contrast (quantum bandwidth factor and C by inner CV, minus the wide RBF SVM)' if key == 'S3w' else
                 'Primary contrast with the widened RBF (quantum with the bandwidth rule, minus the tuned RBF SVM on the wider grid)')
        for metric in ('f1', 'auc'):
            S += [f'## {title}, test {"F1" if metric == "f1" else "AUC"}', '']
            S += table(key, metric)
            S += ['']
            for rk in READINGS:
                _, c0, c1, _ = crow(key, metric, rk)
                ch = changed_cells(T, key, metric, rk)
                S.append(f'- {LABEL[rk].capitalize()}: {words(key, metric, rk)}; {len(ch)} of 33 cells change their verdict'
                         + (': ' + '; '.join(f'{ENC[m]} q = {q} {va} to {vb}' for m, q, va, _, vb, _ in ch) if ch else '')
                         + f'. Mean {"F1" if metric == "f1" else "AUC"} difference over the 33 cells: {mean33(key, rk, 0, metric):+.4f} at stage 0, {mean33(key, rk, MAX_STAGE, metric):+.4f} at the final stage.')
            x = sel(T, key, metric, 'C', MAX_STAGE)
            lo, hi = x.loc[x.mean_diff.idxmin()], x.loc[x.mean_diff.idxmax()]
            S += [f'- Seeds 0 to 19, final stage: smallest cell difference {lo.mean_diff:+.3f} ({ENC[lo.model]}, q = {lo.q_label}), 90 percent interval [{lo.ci90_lo:+.3f}, {lo.ci90_hi:+.3f}], verdict {lo.verdict}; '
                  f'largest {hi.mean_diff:+.3f} ({ENC[hi.model]}, q = {hi.q_label}), 90 percent interval [{hi.ci90_lo:+.3f}, {hi.ci90_hi:+.3f}], verdict {hi.verdict}.', '']
            S += ['Per encoder, seeds 0 to 19 (stored tables, stage 0, final stage): '
                  + '; '.join(f'{ENC[m]} {cs(crow(key, metric, "C", m)[0])}, {cs(crow(key, metric, "C", m)[1])}, {cs(crow(key, metric, "C", m)[2])}' for m in models) + '.', '']
    S += ['## The widening rule, per cell family', '', '| model | encoder | final stage | how it ended |', '|---|---|---|---|']
    for f in FAMILIES:
        for m in models:
            how, _ = rule_summary(rule, K, f, m)
            S.append(f'| {FAMNAME[f]} | {ENC[m]} | {K[(f, m)]} | {how} |')
    S += ['', '## What the wider grids change in the tuned models (mean over the 220 fits of an encoder)', '',
          '| model | encoder | fits whose pick changed | test F1, stage 0 | test F1, final stage | inner-CV F1, stage 0 | inner-CV F1, final stage |', '|---|---|---|---|---|---|---|']
    for f in FAMILIES:
        gt, gc = gains(f), gains(f, 'cv_f1')
        for (m, a, b), (_, c, d) in zip(gt, gc):
            x = P[(P.family == f) & (P.model == m)]
            aa = x[x.stage == 0].set_index(['q_label', 'seed'])
            bb = x[x.stage == MAX_STAGE].set_index(['q_label', 'seed']).reindex(aa.index)
            S.append(f'| {FAMNAME[f]} | {ENC[m]} | {int(((aa.bw_name != bb.bw_name) | (aa.C != bb.C)).sum())} of {len(aa)} | {a:.4f} | {b:.4f} | {c:.4f} | {d:.4f} |')
    S += ['', '## Ends still hit after stage three', '',
          ('None: the rule was met for every family.' if not still else
           'After three extension stages the tuning of ' + '; '.join(f'{FAMNAME[f]} on {ENC[m]}' for f, m in still)
           + ' is not shown to be interior; the verdicts that involve these families are reported with this caveat and are not called final.'), '']
    S += full_section('## Sensitivity added after the results were seen: every ladder value for every family')
    _, a0, a1, _ = crow('S3w', 'f1', 'C')
    _, b0, b1, _ = crow('C2w', 'f1', 'C')
    S += ['## Draft sentence (to be placed by the owner; every number is in the tables above)', '',
          f'"In a post hoc check, the grids of every tuned model were widened beyond the ends that inner cross-validation selected often, by a rule fixed in advance '
          f'(at most three stages; selection on training rows only). With all 20 seeds the jointly tuned quantum kernel SVM then tied the wide RBF SVM in {a1[0]} of 33 cells, '
          f'was lower in {a1[1]}, higher in {a1[2]} and not settled in {a1[3]} ({a0[0]}, {a0[1]}, {a0[2]} and {a0[3]} on the stored grids in the same run), and the quantum kernel SVM '
          f'with the bandwidth rule tied the tuned RBF SVM on its widened grid in {b1[0]}, was lower in {b1[1]}, higher in {b1[2]} and not settled in {b1[3]} '
          f'({b0[0]}, {b0[1]}, {b0[2]} and {b0[3]} on the stored grid). This is a further look at the same seeds."', '']
    open(os.path.join(out, 'paper_sentence.md'), 'w').write('\n'.join(S) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parts', default=PARTS)
    ap.add_argument('--out', default=HERE)
    ap.add_argument('--allow-incomplete', action='store_true')
    a = ap.parse_args()
    out = a.out
    os.makedirs(out, exist_ok=True)
    fw = sorted(glob.glob(os.path.join(a.parts, 'wide', '*.csv')))
    fs = sorted(glob.glob(os.path.join(a.parts, 'stored_format', '*.csv')))
    W = pd.concat([pd.read_csv(p, dtype={'q_label': str, 'bw_name': str}) for p in fw], ignore_index=True)
    S = pd.concat([pd.read_csv(p) for p in fs], ignore_index=True)
    S['q_label'] = S['q_label'].astype(str)
    S['rbfcv_gamma'] = S['rbfcv_gamma'].astype(str)
    assert not W.duplicated(['model', 'q_label', 'seed', 'family', 'bw_name', 'C']).any(), 'duplicate grid points'
    assert not S.duplicated(['prep', 'model', 'q_label', 'seed', 'beta_name']).any(), 'duplicate stored-format rows'
    assert set(W.prep) == {PREP} and set(S.prep) == {PREP}
    n_rows_w = len(W)
    capped = W[W.not_converged > 0]
    W = prepare_points(W[W.not_converged == 0])          # a grid point with a fit that reached the solver cap is not eligible (RUNBOOK.md)
    W['degenerate'] = ((W.n_pred_pos == 0) | (W.n_pred_pos == W.N_test)).astype(int)
    ps = agg.per_seed_table(S).set_index(['model', 'q_label', 'seed']).sort_index()
    n_fits = len(ps)
    complete = (n_rows_w == 33 * 20 * N_POINTS and len(S) == 33 * 20 * 4 and len(fw) == 132 and len(fs) == 132)
    models = [m for m in MODELS if m in set(W.model)]
    ctl = ['Controls of aggregate_wide.py (written by the script)', '']
    ctl.append(f'1. Rows: {n_rows_w} grid-point rows from {len(fw)} files (126,720 from 132 expected), {len(S)} stored-design rows from {len(fs)} files '
               f'(2,640 from 132 expected), {n_fits} fits (660 expected). Grid points with a fit that reached the solver cap, not eligible for selection: '
               f'{len(capped)}' + ('' if not len(capped) else ' (' + ', '.join(f'{k[0]} C = {k[1]:g}: {v}' for k, v in capped.groupby(['family', 'C']).size().items()) + ')') + '.')

    # ---- the rule, the picks
    rule_rows, picks, K = [], {}, {}
    for f in FAMILIES:
        for m in models:
            Wf = W[(W.family == f) & (W.model == m)]
            rounds, pk, k = staged(Wf)
            K[(f, m)] = k
            for r in rounds:
                r.update({'family': f, 'model': m, 'final_stage': k})
                rule_rows.append(r)
            for t, p in pk.items():
                picks[(f, m, t)] = p
    rule = pd.DataFrame(rule_rows)
    full_rows = []
    for f in FAMILIES:                                   # sensitivity, not by the rule: every ladder value is available to every family
        for m in models:
            Wf = W[(W.family == f) & (W.model == m)].copy()
            Wf['entry'] = np.maximum(Wf.bl, Wf.cl).astype(float)
            p = pick(Wf)
            picks[(f, m, FULL)] = p
            r = end_stats(Wf, p)
            r.update({'family': f, 'model': m})
            full_rows.append(r)
    full_ends = pd.DataFrame(full_rows)[['family', 'model', 'fits', 'share_bw_low', 'bw_last', 'bw_prev', 'cv_bw_last', 'cv_bw_prev', 'flat_bw',
                                         'share_C_high', 'C_last', 'C_prev', 'cv_C_last', 'cv_C_prev', 'flat_C', 'share_bw_high', 'share_C_low']]
    full_ends.to_csv(os.path.join(out, 'full_ladder_ends.csv'), index=False)
    first = ['family', 'model', 'stage', 'final_stage', 'fits', 'grid_points_per_fit', 'bw_steps', 'C_steps', 'share_bw_low', 'bw_last', 'bw_prev',
             'cv_bw_last', 'cv_bw_prev', 'flat_bw', 'hit_bw_low', 'share_C_high', 'C_last', 'C_prev', 'cv_C_last', 'cv_C_prev', 'flat_C',
             'hit_C_high', 'share_bw_high', 'share_C_low', 'next']
    rule[first].to_csv(os.path.join(out, 'wide_rule.csv'), index=False)
    pk_rows = []
    for (f, m, t), p in picks.items():
        x = p.reset_index()[['q_label', 'seed', 'bw_name', 'bw_value', 'C', 'entry', 'cv_f1', 'test_f1', 'test_auc', 'collapse', 'n_pred_pos', 'degenerate']]
        x.insert(0, 'stage', t)
        x.insert(0, 'model', m)
        x.insert(0, 'family', f)
        pk_rows.append(x)
    P = pd.concat(pk_rows, ignore_index=True)
    P['_q'] = P.q_label.map({q: i for i, q in enumerate(Q_ORDER)})
    P = P.sort_values(['family', 'model', 'stage', '_q', 'seed']).drop(columns='_q')
    P.to_csv(os.path.join(out, 'picks_by_stage.csv'), index=False)
    sh = (P.groupby(['family', 'model', 'stage', 'bw_name', 'C']).size().rename('fits').reset_index())
    sh['share'] = sh.fits / sh.groupby(['family', 'model', 'stage']).fits.transform('sum')
    sh.to_csv(os.path.join(out, 'selection_shares.csv'), index=False)

    # ---- control: stage 0 picks against the picks of the stored code in the stored-design rows
    def frame_of(f, t):
        return pd.concat({m: picks[(f, m, t)] for m in models}, names=['model'])
    bad = {}
    q0, w0, c0 = frame_of('Q', 0), frame_of('RBFW', 0), frame_of('RBFCV', 0)
    j = ps.join(q0[['bw_name', 'C', 'test_f1', 'test_auc']].rename(columns=lambda x: 'w_' + x))
    bad['Q_sel'] = int(((j.q_sel_beta.astype(str) != j.w_bw_name) | (j.q_sel_C.astype(float) != j.w_C) | (j.q_sel_f1 != j.w_test_f1) | (j.q_sel_auc != j.w_test_auc)).sum())
    j = ps.join(w0[['bw_name', 'C', 'test_f1', 'test_auc']].rename(columns=lambda x: 'w_' + x))
    bad['RBF_wide'] = int(((j.rbfwide_gamma_mult.astype(float) != j.w_bw_name.astype(float)) | (j.rbfwide_C.astype(float) != j.w_C) | (j.rbfwide_f1 != j.w_test_f1) | (j.rbfwide_auc != j.w_test_auc)).sum())
    j = ps.join(c0[['bw_name', 'C', 'test_f1', 'test_auc']].rename(columns=lambda x: 'w_' + x))
    gnorm = lambda x: 'scale' if str(x) == 'scale' else float(x)      # noqa: E731
    gdiff = np.array([gnorm(x) != gnorm(y) for x, y in zip(j.rbfcv_gamma, j.w_bw_name)])
    bad['RBF_cv'] = int((gdiff | (j.rbfcv_C.astype(float) != j.w_C) | (j.rbfcv_f1 != j.w_test_f1) | (j.rbfcv_auc != j.w_test_auc)).sum())
    ctl.append(f'2. Stage 0 (stored grid) picks derived from the grid-point table against the picks of the stored code in the same run, '
               f'{n_fits} fits each (selected values, test F1 and test AUC): differences Q_sel {bad["Q_sel"]}, RBF_wide {bad["RBF_wide"]}, RBF_cv {bad["RBF_cv"]}.')
    n, nb, worst = control_verdict_code()
    ctl.append(f'3. The verdict code of this script on the stored per-seed rows of seeds 0 to 19 against the stored verdict tables '
               f'(two contrasts, F1 and AUC, three readings): {n} verdicts, {nb} differ, largest difference of a mean or adjusted p value {worst:.1e}.')
    controls_ok = (sum(bad.values()) == 0 and nb == 0 and worst < 1e-9)

    # ---- verdicts per stage
    qcv = ps[['q_cv_rule_f1', 'q_cv_rule_auc', 'q_cv_rule_degenerate']].rename(columns={'q_cv_rule_f1': 'f1', 'q_cv_rule_auc': 'auc', 'q_cv_rule_degenerate': 'degenerate'})
    rows = []
    for t in list(range(MAX_STAGE + 1)) + [FULL]:
        rows += verdict_rows(frame(frame_of('Q', t)), frame(frame_of('RBFW', t)), 'S3w', t, models)
        rows += verdict_rows(qcv, frame(frame_of('RBFCV', t)), 'C2w', t, models)
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(out, 'paired_tests_wide.csv'), index=False)
    st = stored_tables()
    crow = []
    for key in CONTRASTS:
        for metric in ('f1', 'auc'):
            for rk in READINGS:
                for m in models + ['all']:
                    r = {'contrast': key, 'metric': metric, 'reading': rk, 'encoder': m}
                    ref = st[rk][(st[rk].contrast == CONTRASTS[key][1]) & (st[rk].metric == metric)]
                    ref = ref if m == 'all' else ref[ref.model == m]
                    r.update(dict(zip(['stored_tie', 'stored_lower', 'stored_higher', 'stored_not_settled'], cnt(ref))))
                    for t in list(range(MAX_STAGE + 1)) + [FULL]:
                        x = T[(T.contrast == key) & (T.metric == metric) & (T.reading == rk) & (T.stage == t)]
                        x = x if m == 'all' else x[x.model == m]
                        pre = 'full_ladder' if t == FULL else f'stage{t}'
                        r.update(dict(zip([f'{pre}_tie', f'{pre}_lower', f'{pre}_higher', f'{pre}_not_settled'], cnt(x))))
                    crow.append(r)
    counts = pd.DataFrame(crow)
    counts.to_csv(os.path.join(out, 'counts_wide.csv'), index=False)
    status = ('COMPLETE' if complete and controls_ok else
              'CONTROL FAILED (see controls.txt): not a reported result' if not controls_ok else
              f'INCOMPLETE ({n_rows_w} of 126,720 grid-point rows, {len(fw)} of 132 files): not a reported result')
    ctl += ['', f'Status: {status}']
    open(os.path.join(out, 'controls.txt'), 'w').write('\n'.join(ctl) + '\n')
    print('\n'.join(ctl))
    if not complete:
        print(rule[first].to_string(index=False))
        sys.exit(0 if a.allow_incomplete and controls_ok else 'incomplete parts or failed control: tables and controls written, no README')
    write_texts(out, status, rule, K, P, T, counts, models, bad, (n, nb), full_ends)
    print(open(os.path.join(out, 'paper_sentence.md')).read())
    if not controls_ok:
        sys.exit(1)


if __name__ == '__main__':
    main()
