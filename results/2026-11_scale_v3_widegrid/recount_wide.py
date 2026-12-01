#!/usr/bin/env python
"""
recount_wide.py: results/2026-11_scale_v3_widegrid, independent recount (RUNBOOK.md, Outputs).

Written from scratch.  It imports nothing from aggregate_wide.py or from the stored aggregate.py and
reads the part files directly (csv module).  From the table of grid points it applies the stopping rule
per cell family, makes the pick of every fit at every stage, and recomputes the verdicts of the two
contrasts (jointly tuned: Q minus RBFW; primary with the widened RBF: Q_cv at the rule beta minus RBFCV)
on test F1 and test AUC for seeds 0 to 9, 10 to 19 and 0 to 19, at stage 0 and at the final stage, and
for the sensitivity added after the results were seen (every ladder value, stage label 9).  The result is
compared with wide_rule.csv, picks_by_stage.csv and paired_tests_wide.csv.

Control: from the stored part files of seeds 0 to 9 (results/2026-11_scale_v3) the same code must give
the stored counts of the two contrasts on the primary arm: primary 12, 4, 0, 17 and jointly tuned 22, 1,
0, 10 (tie, quantum lower, quantum higher, not settled).

Rule: paired differences by seed; two one-sided t tests at margin 0.03 and a two-sided paired t test
(scipy.stats.ttest_1samp), each Holm-adjusted over the 11 q of an encoder (Holm step written here).

  python recount_wide.py [--parts DIR] [--tables DIR] [--out recount_wide.txt]
Reads per-seed aggregate rows only.  Exit code 0 if everything agrees.
"""
import argparse
import csv
import glob
import os
import sys

from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
PARTS = '/orcd/pool/005/sebasmos/qsc3_scale_v3_widegrid/parts'
STORED_PARTS = '/orcd/pool/005/sebasmos/qsc3_scale_v3/parts'
ENCODERS = ['medsiglip-448', 'rad-dino', 'vit-patch32-cls']
QS = ['20', '24', '28', '32', '48', '64', '96', '128', '256', '512', 'full']
FAMILIES = ['Q', 'RBFW', 'RBFCV']
C0 = [0.01, 0.1, 1.0, 10.0, 100.0]
C_LADDER = [1000.0, 10000.0, 100000.0]
BW0 = {'Q': ['1', '1/2', '1/4', '1/sqrt(q/16)'], 'RBFW': ['0.01', '0.03', '0.1', '0.3', '1', '3', '10'], 'RBFCV': ['scale', '0.01', '0.1', '1']}
BW_LADDER = {'Q': ['1/8', '1/16', '1/32'], 'RBFW': ['0.003', '0.001', '0.0003'], 'RBFCV': ['0.001', '0.0001', '1e-05']}
FRACTION = {'1': 1.0, '1/2': 0.5, '1/4': 0.25, '1/8': 0.125, '1/16': 0.0625, '1/32': 0.03125}
RULE_BETA = '1/sqrt(q/16)'
MARGIN, ALPHA, SHARE, TOL, LAST = 0.03, 0.05, 0.10, 0.002, 3
FULL = 9          # stage label of the sensitivity with every ladder value
SETS = [('A', range(0, 10)), ('B', range(10, 20)), ('C', range(0, 20))]


def fixed_position(family, name):
    """Value of a point on the fixed bandwidth axis, or None for the rule beta and for gamma = scale."""
    if family == 'Q':
        return FRACTION.get(name)
    return None if name == 'scale' else float(name)


def read_wide(folder):
    """family -> encoder -> (q, seed) -> list of grid points; points with a fit at the solver cap are left out."""
    data = {f: {e: {} for e in ENCODERS} for f in FAMILIES}
    n_rows = n_files = n_cap = 0
    for path in sorted(glob.glob(os.path.join(folder, 'wide', '*.csv'))):
        n_files += 1
        with open(path, newline='') as fh:
            for r in csv.DictReader(fh):
                n_rows += 1
                if int(r['not_converged']) > 0:
                    n_cap += 1
                    continue
                f, name, C = r['family'], r['bw_name'], float(r['C'])
                p = {'name': name, 'bw': float(r['bw_value']), 'C': C, 'cv': float(r['cv_f1']), 'f1': float(r['test_f1']),
                     'auc': float(r['test_auc']), 'bl': 0 if name in BW0[f] else BW_LADDER[f].index(name) + 1,
                     'cl': 0 if C in C0 else C_LADDER.index(C) + 1, 'fix': fixed_position(f, name)}
                bi, ci = (BW0[f].index(name) if name in BW0[f] else 99), (C0 + C_LADDER).index(C)
                p['order0'] = (ci, bi) if f == 'RBFCV' else (bi, ci)
                data[f][r['model']].setdefault((r['q_label'], int(r['seed'])), []).append(p)
    return data, n_rows, n_files, n_cap


def better(p, q):
    """True if point p beats the current best q: higher inner-CV F1, then earlier entry, then the order of the runbook."""
    if q is None or p['cv'] > q['cv']:
        return True
    if p['cv'] < q['cv']:
        return False
    kp = (p['entry'],) + (p['order0'] if p['entry'] == 0 else (-p['bw'], p['C']))
    kq = (q['entry'],) + (q['order0'] if q['entry'] == 0 else (-q['bw'], q['C']))
    return kp < kq


def run_rule(fits):
    """fits: (q, seed) -> points of one family and encoder.  Returns the path [(bw steps, C steps)], picks per stage, final stage."""
    for pts in fits.values():
        for p in pts:
            p['entry'] = 0 if (p['bl'] == 0 and p['cl'] == 0) else None
    kb = kc = 0
    path, picks = [], {}
    for t in range(LAST + 1):
        chosen, at_low, at_chigh = {}, 0, 0
        prof_bw, prof_c = {}, {}
        for key, pts in fits.items():
            grid = [p for p in pts if p['entry'] is not None]
            best = None
            for p in grid:
                if better(p, best):
                    best = p
            chosen[key] = best
            at_low += best['bw'] == min(p['bw'] for p in grid)
            at_chigh += best['C'] == max(p['C'] for p in grid)
            fixed = sorted({p['fix'] for p in grid if p['fix'] is not None})[:2]
            for v in fixed:
                prof_bw.setdefault(v, []).append(max(p['cv'] for p in grid if p['fix'] == v))
            for c in sorted({p['C'] for p in grid})[-2:]:
                prof_c.setdefault(c, []).append(max(p['cv'] for p in grid if p['C'] == c))
        n = len(fits)
        mean = lambda x: sum(x) / len(x)        # noqa: E731
        vb, vc = sorted(prof_bw), sorted(prof_c)
        flat_b = abs(mean(prof_bw[vb[0]]) - mean(prof_bw[vb[1]])) <= TOL
        flat_c = abs(mean(prof_c[vc[-1]]) - mean(prof_c[vc[-2]])) <= TOL
        hit_b, hit_c = (at_low / n > SHARE and not flat_b), (at_chigh / n > SHARE and not flat_c)
        picks[t] = chosen
        path.append((kb, kc, at_low / n, at_chigh / n, hit_b, hit_c))
        if t == LAST or not (hit_b or hit_c):
            break
        kb, kc = kb + int(hit_b), kc + int(hit_c)
        for pts in fits.values():
            for p in pts:
                if p['entry'] is None and p['bl'] <= kb and p['cl'] <= kc:
                    p['entry'] = t + 1
    final = len(path) - 1
    for t in range(final + 1, LAST + 1):
        picks[t] = picks[final]
    # sensitivity added after the results were seen (stage label 9): every ladder value is available
    chosen = {}
    for key, pts in fits.items():
        best = None
        for p in pts:
            p['entry'] = max(p['bl'], p['cl'])
            if better(p, best):
                best = p
        chosen[key] = best
    picks[FULL] = chosen
    return path, picks, final


def holm(pvals):
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adjusted, running = [None] * len(pvals), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adjusted[i] = running
    return adjusted


def verdicts(diff, seeds):
    """diff: (encoder, q, seed) -> difference.  Returns (encoder, q) -> (verdict, mean)."""
    out = {}
    for e in ENCODERS:
        rows = []
        for q in QS:
            d = [diff[(e, q, s)] for s in seeds if (e, q, s) in diff]
            m = sum(d) / len(d)
            if max(d) == min(d):
                p2, pe = (1.0 if m == 0 else 0.0), (0.0 if abs(m) < MARGIN else 1.0)
            else:
                p2 = float(stats.ttest_1samp(d, 0.0).pvalue)
                pe = max(float(stats.ttest_1samp(d, -MARGIN, alternative='greater').pvalue),
                         float(stats.ttest_1samp(d, MARGIN, alternative='less').pvalue))
            rows.append((q, m, p2, pe))
        a2, ae = holm([r[2] for r in rows]), holm([r[3] for r in rows])
        for (q, m, _, _), x2, xe in zip(rows, a2, ae):
            out[(e, q)] = ('PARITY' if xe < ALPHA else ('QUANTUM LOWER' if m < 0 else 'QUANTUM HIGHER') if x2 < ALPHA else 'NOT SHOWN', m)
    return out


def counts(v):
    c = [x[0] for x in v.values()]
    return (c.count('PARITY'), c.count('QUANTUM LOWER'), c.count('QUANTUM HIGHER'), c.count('NOT SHOWN'))


def read_stored_design(folder, pattern='train_only__*.csv'):
    """(encoder, q, seed) -> stored-design values needed here: Q_cv at the rule beta, RBF_cv, RBF_wide and the jointly tuned pick."""
    rows = {}
    for path in sorted(glob.glob(os.path.join(folder, pattern))):
        with open(path, newline='') as fh:
            for r in csv.DictReader(fh):
                rows.setdefault((r['model'], r['q_label'], int(r['seed'])), {})[r['beta_name']] = r
    out = {}
    for key, by_beta in rows.items():
        rule = by_beta[RULE_BETA]
        best = None
        for b in BW0['Q']:
            for C in ('0.01', '0.1', '1', '10', '100'):
                s = float(by_beta[b][f'qsvm_bal_cvf1_C{C}'])
                if best is None or s > best[0]:
                    best = (s, b, C)
        _, b, C = best
        out[key] = {'qcv_f1': float(rule['qcv_test_f1']), 'qcv_auc': float(rule['qcv_test_auc']),
                    'rbfcv_f1': float(rule['rbfcv_test_f1']), 'rbfcv_auc': float(rule['rbfcv_test_auc']),
                    'rbfwide_f1': float(rule['rbfwide_test_f1']), 'rbfwide_auc': float(rule['rbfwide_test_auc']),
                    'qsel_f1': float(by_beta[b][f'qsvm_bal_testf1_C{C}']), 'qsel_auc': float(by_beta[b][f'qsvm_bal_testauc_C{C}'])}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parts', default=PARTS)
    ap.add_argument('--tables', default=HERE)
    ap.add_argument('--out', default=os.path.join(HERE, 'recount_wide.txt'))
    a = ap.parse_args()
    L = ['Independent recount of the wide-grid run (written by recount_wide.py from the part files)', '']
    ok = True

    # ---- control on the stored parts of seeds 0 to 9
    st = read_stored_design(STORED_PARTS)
    c2 = counts(verdicts({k: v['qcv_f1'] - v['rbfcv_f1'] for k, v in st.items()}, range(10)))
    s3 = counts(verdicts({k: v['qsel_f1'] - v['rbfwide_f1'] for k, v in st.items()}, range(10)))
    good = c2 == (12, 4, 0, 17) and s3 == (22, 1, 0, 10)
    ok = ok and good
    L += [f'Control on the stored part files of seeds 0 to 9 (primary arm, test F1): primary contrast {c2} (stored 12, 4, 0, 17), '
          f'jointly tuned contrast {s3} (stored 22, 1, 0, 10): {"ok" if good else "DIFF"}', '']

    # ---- the rule and the picks
    data, n_rows, n_files, n_cap = read_wide(a.parts)
    sd = read_stored_design(os.path.join(a.parts, 'stored_format'), '*.csv')
    L.append(f'Grid-point rows read: {n_rows} from {n_files} files (126,720 from 132 expected); left out because a fit reached the solver cap: {n_cap}; '
             f'stored-design fits read: {len(sd)} (660 expected).')
    ok = ok and n_rows == 126720 and n_files == 132 and len(sd) == 660
    paths, picks, final = {}, {}, {}
    for f in FAMILIES:
        for e in ENCODERS:
            paths[(f, e)], picks[(f, e)], final[(f, e)] = run_rule(data[f][e])
    rule_ref = {}
    with open(os.path.join(a.tables, 'wide_rule.csv'), newline='') as fh:
        for r in csv.DictReader(fh):
            rule_ref[(r['family'], r['model'], int(r['stage']))] = (int(r['bw_steps']), int(r['C_steps']), float(r['share_bw_low']), float(r['share_C_high']), int(r['final_stage']))
    bad_rule = 0
    for (f, e), path in paths.items():
        for t, (kb, kc, sl, sc, _, _) in enumerate(path):
            ref = rule_ref.get((f, e, t))
            if ref is None or ref[0] != kb or ref[1] != kc or abs(ref[2] - sl) > 1e-12 or abs(ref[3] - sc) > 1e-12 or ref[4] != final[(f, e)]:
                bad_rule += 1
        if (f, e, len(path)) in rule_ref:
            bad_rule += 1
    L.append('Final stage per family (model, encoder: stage; bandwidth steps, C steps): '
             + '; '.join(f'{f} {e}: {final[(f, e)]}; {paths[(f, e)][-1][0]}, {paths[(f, e)][-1][1]}' for f in FAMILIES for e in ENCODERS))
    L.append(f'Stages of the rule compared with wide_rule.csv (steps, the two end shares, final stage): {sum(len(p) for p in paths.values())} stage rows, {bad_rule} differ.')
    pick_ref = {}
    with open(os.path.join(a.tables, 'picks_by_stage.csv'), newline='') as fh:
        for r in csv.DictReader(fh):
            pick_ref[(r['family'], r['model'], int(r['stage']), r['q_label'], int(r['seed']))] = (r['bw_name'], float(r['C']))
    bad_pick = n_pick = 0
    for (f, e), by_stage in picks.items():
        for t, chosen in by_stage.items():
            for (q, s), p in chosen.items():
                n_pick += 1
                bad_pick += pick_ref.get((f, e, t, q, s)) != (p['name'], p['C'])
    L.append(f'Picks compared with picks_by_stage.csv (selected bandwidth value and C): {n_pick} picks, {bad_pick} differ.')
    ok = ok and bad_rule == 0 and bad_pick == 0 and n_pick == len(pick_ref)

    # ---- verdicts at stage 0 and at the final stage
    ref = {}
    with open(os.path.join(a.tables, 'paired_tests_wide.csv'), newline='') as fh:
        for r in csv.DictReader(fh):
            v = 'PARITY' if r['verdict'].startswith('PARITY') else r['verdict']
            ref[(r['contrast'], r['metric'], r['reading'], int(r['stage']), r['model'], r['q_label'])] = (v, float(r['mean_diff']))
    total = differ = 0
    worst = 0.0
    L += ['', 'Verdict counts recomputed (tie, quantum lower, quantum higher, not settled):']
    for contrast in ('S3w', 'C2w'):
        for metric in ('f1', 'auc'):
            for stage in (0, LAST, FULL):
                diff = {}
                for e in ENCODERS:
                    cl = picks[('RBFW' if contrast == 'S3w' else 'RBFCV', e)][stage]
                    qp = picks[('Q', e)][stage]
                    for (q, s), p in cl.items():
                        quantum = qp[(q, s)][metric] if contrast == 'S3w' else sd[(e, q, s)][f'qcv_{metric}']
                        diff[(e, q, s)] = quantum - p[metric]
                line = []
                for key, seeds in SETS:
                    v = verdicts(diff, seeds)
                    line.append(f'{key} {counts(v)}')
                    for (e, q), (verdict, m) in v.items():
                        total += 1
                        r = ref.get((contrast, metric, key, stage, e, q))
                        if r is None or r[0] != verdict:
                            differ += 1
                            L.append(f'    DIFF {contrast} {metric} {key} stage {stage} {e} q={q}: recount {verdict}, table {None if r is None else r[0]}')
                        else:
                            worst = max(worst, abs(r[1] - m))
                L.append(f'  {"jointly tuned" if contrast == "S3w" else "primary with the widened RBF"}, test {"F1" if metric == "f1" else "AUC"}, '
                         f'{"stage 0" if stage == 0 else "final stage" if stage == LAST else "every ladder value (sensitivity)"}: ' + '; '.join(line))
    ok = ok and differ == 0 and worst < 1e-9
    L += ['', f'Result: {total} verdicts recomputed, {differ} differ from paired_tests_wide.csv (largest difference of a mean {worst:.1e}); '
          f'rule stages that differ {bad_rule}; picks that differ {bad_pick}; control on the stored parts {"holds" if good else "does NOT hold"}. '
          f'{"ALL AGREE" if ok else "NOT ALL AGREE"}']
    text = '\n'.join(L) + '\n'
    open(a.out, 'w').write(text)
    print(text)
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
