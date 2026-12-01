#!/usr/bin/env python
"""
flq_readme.py -- results/2026-11_favourable_regime_large_q: README.md and paper_sentence.md, written from the tracked
CSV files of this folder and decision.json only (flq_aggregate.py and flq_recount.py write them).  Every number
printed is read from those files.  No git.

  python flq_readme.py [--dir .]
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = ['medsiglip-448-v2', 'rad-dino']
MNAME = {'medsiglip-448-v2': 'MedSigLIP', 'rad-dino': 'RAD-DINO'}
BEST = 'best classical model (19 candidates)'
BEXT = 'best classical model (19 candidates), quantum C grid after the widening rule'
RBF = 'tuned RBF SVM, no cap'
STATUS = ('Post hoc. Labels engineered from the quantum kernel itself (not a clinical task). One feature map (the two-repetition map `bsp_r2`). '
          'Simulation without noise. Two encoders. Seeds 10 to 19 share about 48 percent of their images with seeds 0 to 9.')
WORDS = {'GROWS': 'the lead keeps growing beyond 16 qubits', 'PERSISTS': 'the lead persists without growing',
         'SHRINKS': 'the lead shrinks but stays above zero', 'NO LEAD': 'no lead', 'REVERSED': 'the lead is reversed'}


def sg(x, nd=4):
    return 'n/a' if x is None or (isinstance(x, float) and np.isnan(x)) else f'{x:+.{nd}f}'


def fx(x, nd=4):
    return 'n/a' if x is None or (isinstance(x, float) and np.isnan(x)) else f'{x:.{nd}f}'


def ex(x):
    return 'n/a' if x is None or (isinstance(x, float) and np.isnan(x)) else f'{float(x):.1e}'


def table(head, rows):
    out = ['| ' + ' | '.join(head) + ' |', '|' + '|'.join(['---'] * len(head)) + '|']
    out += ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]
    return '\n'.join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default=HERE)
    a = ap.parse_args()
    D = a.dir

    def rd(name, **kw):
        p = os.path.join(D, name)
        return pd.read_csv(p, **kw) if os.path.exists(p) and os.path.getsize(p) > 5 else None

    ser, conc, edge, ext = rd('series.csv'), rd('concentration.csv'), rd('edge_shares.csv'), rd('extension.csv')
    picks, kchk, caps, cost = rd('picks.csv'), rd('kernel_checks.csv'), rd('cap_counts.csv'), rd('cost.csv')
    gates, smoke, smlp, rec = rd('gates.csv'), rd('smoke_reproduction.csv'), rd('smoke_perceptron.csv'), rd('recount.csv')
    per = rd('per_seed.csv')
    grow, lad = rd('growth_paired.csv'), rd('perceptron_ladder.csv')
    tsz, svs = rd('task_size.csv'), rd('sv_spot_check.csv')
    sv_note = open(os.path.join(D, 'sv32_note.md')).read().strip() if os.path.exists(os.path.join(D, 'sv32_note.md')) else ''
    s4u, s4s, s4r, s4x = rd('stage4_per_unit.csv'), rd('stage4_screen.csv'), rd('stage4_recount.csv'), rd('stage4_vs_run10.csv')
    s4d = json.load(open(os.path.join(D, 'stage4_decision.json'))) if os.path.exists(os.path.join(D, 'stage4_decision.json')) else None
    dec = json.load(open(os.path.join(D, 'decision.json')))
    qs_new = sorted(int(q) for q in dec['complete_qubit_counts'])
    qs_all = sorted(set(int(q) for q in ser.q))

    def cell(comp, m, q, ss):
        r = ser[(ser.comparator == comp) & (ser.model == m) & (ser.q == q) & (ser.seedset == ss)]
        return r.iloc[0] if len(r) else None

    def lead(comp, m, q, ss):
        c = cell(comp, m, q, ss)
        return None if c is None else float(c.lead)

    # ------------------------------------------------------------------ tables shared by the README and the sentence file
    def series_table(m):
        rows = []
        for q in qs_all:
            c0, c1, ca = cell(BEST, m, q, 's0-9'), cell(BEST, m, q, 's10-19'), cell(BEST, m, q, 's0-19')
            if ca is None:
                continue
            r = cell(RBF, m, q, 's0-19')
            rows.append([q, ca.source, sg(float(c0.lead)), sg(float(c1.lead)), sg(float(ca.lead)), f'{int(ca.seeds_ahead)}/{int(ca.seeds_tied)}/{int(ca.seeds_behind)}',
                         f'{c0.reading} ({fx(float(c0.p_adjusted))})', f'{c1.reading} ({fx(float(c1.p_adjusted))})', ex(float(ca.p_two_sided)),
                         sg(float(r.lead)) if r is not None else 'n/a'])
        return table(['qubits', 'values', 'lead, seeds 0 to 9', 'lead, seeds 10 to 19', 'lead, seeds 0 to 19', 'seeds ahead / tied / behind (of 20)',
                      'reading, seeds 0 to 9 (adjusted p)', 'reading, seeds 10 to 19 (adjusted p)', 'unadjusted p, 20 seeds', 'lead over the tuned RBF SVM, 20 seeds'], rows)

    def conc_table():
        rows = []
        for m in MODELS:
            for _, r in conc[conc.model == m].sort_values('q').iterrows():
                rows.append([MNAME[m], int(r.q), int(r.n_units), fx(r.offdiag_mean), fx(r.offdiag_sd), fx(r.offdiag_unrounded_median), fx(r['offdiag_frac_lt_1e-3']),
                             fx(r['offdiag_frac_lt_1e-2']), fx(r.eff_rank, 1), fx(r.eff_rank_over_n, 3),
                             fx(r.stored_offdiag_mean) if 'stored_offdiag_mean' in r and not pd.isna(r.stored_offdiag_mean) else 'n/a',
                             'yes' if int(r.concentrated) else 'no'])
        return table(['encoder', 'qubits', 'units', 'mean off-diagonal entry', 'spread (SD) of the off-diagonal entries', 'median off-diagonal entry',
                      'share of entries below 0.001', 'share below 0.01', 'effective rank', 'effective rank / training rows',
                      'mean off-diagonal entry in the stored geometry table', 'concentrated by the runbook thresholds'], rows)

    def edge_table():
        rows = []
        for _, r in edge.sort_values(['scope', 'q']).iterrows():
            rows.append([r.scope if r.scope == 'both encoders' else MNAME[r.scope], int(r.q), int(r.n_units), fx(r.quantum_C_at_lower_end, 3), fx(r.quantum_C_at_upper_end, 3),
                         f'{r.quantum_C_median:g}', fx(r.rbf_C_at_lower_end, 3), fx(r.rbf_C_at_upper_end, 3), fx(r.rbf_gamma_at_lower_end, 3), fx(r.rbf_gamma_at_upper_end, 3)])
        return table(['scope', 'qubits', 'units', 'quantum SVM: C at the lower end (1e-6)', 'quantum SVM: C at the upper end (1e8)', 'quantum SVM: median C',
                      'RBF SVM: C at the lower end', 'RBF SVM: C at the upper end', 'RBF SVM: bandwidth at the lower end', 'RBF SVM: bandwidth at the upper end'], rows)

    # ------------------------------------------------------------------ the sentence for the paper
    head = dec['headline']
    H = head.get('both encoders')

    def L3(m, q, ss='s0-19'):
        v = lead(BEST, m, q, ss)
        return 'n/a' if v is None else f'{v:.3f}'
    a16, b16 = L3(MODELS[0], 16), L3(MODELS[1], 16)
    sent = []
    how = []
    by = {int(q): '; '.join(sorted(set(g.kernel_by.astype(str)))) for q, g in kchk.groupby('q')} if kchk is not None else {}
    q_sv = [q for q in qs_new if by.get(q, '').startswith('exact state vectors')]
    q_mps = [q for q in qs_new if q not in q_sv]

    def lst(v):
        v = [str(x) for x in v]
        return v[0] if len(v) == 1 else ', '.join(v[:-1]) + ' and ' + v[-1]
    pending = [q for q in (28, 32) if q not in qs_new]
    status = STATUS
    if pending and qs_new:
        status += (' **Part 1 of 2.** This file covers ' + lst(qs_new) + ' qubits; ' + lst(pending) + ' qubits ' + ('are' if len(pending) > 1 else 'is')
                   + ' still running, and this file is rewritten when they are complete.')
    if q_sv:
        how.append('exact state vectors at ' + lst(q_sv) + ' qubits')
    if q_mps:
        how.append('a matrix product state of bond dimension 4, which reproduced the exact kernels at 16, 20 and 24 qubits, at ' + lst(q_mps))
    sent.append('In a further post hoc run we extended this comparison beyond 16 qubits (' + '; '.join(how) + '), with the same engineered labels, '
                'the quantum SVM fitted with no iteration cap and the best of the same 19 tuned classical candidates per unit.')
    if H is None:
        sent.append('The outcome of the rule is not available: the qubit counts 20 and 24 are not both complete.')
    else:
        def both(q):
            return f'{L3(MODELS[0], q)} (MedSigLIP) and {L3(MODELS[1], q)} (RAD-DINO)'
        base = f'at 20 qubits the lead over the best classical model is {both(20)} accuracy over 20 seeds and at 24 qubits {both(24)}, against {a16} and {b16} at 16 qubits'
        if H == 'GROWS':
            sent.append(f'The lead keeps growing beyond 16 qubits: {base}, above the lead at 16 qubits in both sets of ten seeds and both encoders.')
        elif H == 'PERSISTS':
            sent.append(f'The lead persists without growing: {base}; the quantum SVM is ahead in both sets of ten seeds and both encoders, but the lead is not above '
                        'the lead at 16 qubits in both sets at both qubit counts.')
        elif H == 'SHRINKS':
            sent.append(f'The lead shrinks but stays above zero: {base}.')
        elif H == 'NO LEAD':
            sent.append(f'Beyond 16 qubits the quantum SVM shows no lead over the best classical model: {base}.')
        elif H == 'REVERSED':
            sent.append(f'Beyond 16 qubits the lead is reversed, the best classical model is ahead: {base}.')
        else:
            sent.append('The two encoders differ: ' + '; '.join(f'with {MNAME[m]} {WORDS[head[m]]}' for m in MODELS) + f' ({base}).')
        cells = [dec['per_qubit_count'][m][str(q)] for m in MODELS for q in (20, 24)]
        n_ahead = sum(c['reading'][ss] == 'ahead' for c in cells for ss in ('s0-9', 's10-19'))
        sent.append(f'By the paired test of the stored analysis the quantum SVM is ahead in {n_ahead} of the 8 cells of encoder, qubit count (20, 24) and set of ten seeds.')
    later = [q for q in (28, 32) if q in qs_new]
    if later:
        sent.append('At ' + ' and '.join(str(q) for q in later) + ' qubits the lead is ' + ' and '.join(L3(MODELS[0], q) for q in later) + ' (MedSigLIP) and '
                    + ' and '.join(L3(MODELS[1], q) for q in later) + ' (RAD-DINO) (' + '; '.join(
                        f'{MNAME[m]} {q} qubits: {WORDS[dec["per_qubit_count"][m][str(q)]["outcome"]]}' for m in MODELS for q in later) + ').')
    qmax = max(qs_all)

    def cm(m, q):
        r = conc[(conc.model == m) & (conc.q == q)]
        return 'n/a' if len(r) == 0 else f'{float(r.offdiag_mean.iloc[0]):.3f}'
    sent.append(f'Over this range the kernel concentrates: its mean off-diagonal entry falls from {cm(MODELS[0], 16)} (MedSigLIP) and {cm(MODELS[1], 16)} (RAD-DINO) at 16 '
                f'qubits to {cm(MODELS[0], qmax)} and {cm(MODELS[1], qmax)} at {qmax}.')
    flagged = sorted({int(q) for m in MODELS for q, v in dec['concentrated'].get(m, {}).items() if v and int(q) in qs_new})
    if flagged:
        who = {q: [MNAME[m] for m in MODELS if dec['concentrated'].get(m, {}).get(str(q))] for q in flagged}
        where = '; '.join(f'at {q} qubits' + ('' if len(who[q]) == len(MODELS) else ' with ' + ' and '.join(who[q])) for q in flagged)
        sent.append(where[0].upper() + where[1:] + ' the kernel is concentrated at the default bandwidth by the thresholds fixed in advance, so a smaller '
                    'lead there cannot be told apart from this concentration; no bandwidth was tuned.')
    if pending and qs_new:
        sent.append('The runs at ' + lst(pending) + ' qubits are not finished and are not part of this sentence.')
    sent.append('These numbers are post hoc, on labels engineered from the quantum kernel itself, for one feature map, in simulation without noise, with two encoders; '
                'seeds 10 to 19 share about 48 percent of their images with seeds 0 to 9.')
    sentence = ' '.join(sent)
    ps = ['# Sentence for the paper: the engineered-label lead of the two-repetition map beyond 16 qubits', '', status, '',
          'Every number of the sentence is in the tables below (`series.csv`, `concentration.csv`). Lead = test accuracy of the quantum SVM fitted with no iteration cap '
          'minus test accuracy of the best of 19 tuned classical candidates, mean over the seeds. Values at 4 to 16 qubits are the stored combined table '
          '(`results/2026-11_favourable_regime_svm_converged`), values above 16 are this run. Reading: ahead, tie or behind by the exact paired sign-flip test of the '
          'stored analysis with p multiplied by 12, per set of ten seeds.', '']
    for m in MODELS:
        ps += [f'## {MNAME[m]}', '', series_table(m), '']
    ps += ['## Concentration of the kernel (training rows, mean over the seeds)', '', conc_table(), '', '## Draft sentence', '', sentence, '']
    if svs is not None and len(svs):
        bits = []
        for q, g in svs.groupby('q'):
            what = f'{int(g.n_pairs.sum())} pairs of training rows in {len(g)} units at {int(q)} qubits'
            if int(g.within_tolerance.min()) == 1:
                bits.append(f'exact state vectors on {what} agree with the matrix-product-state kernel to within {ex(float(g.max_abs_state_vector_vs_mps.max()))}')
            else:
                bits.append(f'exact state vectors on {what} do not confirm the matrix-product-state kernel to the tolerance (largest difference '
                            f'{ex(float(g.max_abs_state_vector_vs_mps.max()))})')
        ps += ['## Added sentence (amendment 10; not part of the wording fixed in advance)', '',
               'The matrix-product-state kernels were also checked on CPUs with exact state vectors: ' + '; '.join(bits) + ' (tolerance 1e-10 on kernel entries).'
               + ('' if (svs.q == 32).any() else ' No exact state vector was computed at 32 qubits' + ('.' if not sv_note else ': see the README.')), '']
    if s4s is not None and s4d is not None and s4u is not None and len(s4s):
        # the stage 4 check: a block of its own, after and apart from the sentence fixed in advance
        done4 = [int(q) for q in s4d['sizes_with_all_eight_units']]
        enc4 = s4s[s4s.scope.isin(MODELS) & s4s.q.isin(done4)].sort_values(['scope', 'q'])
        u4 = s4u[s4u.q.isin(done4)]
        if len(enc4) and len(u4):
            def per_size(m, col):
                g = enc4[enc4.scope == m]
                return ', '.join(f'{float(r[col]):.3f} at {int(r.q)}' for _, r in g.iterrows())
            esc4 = [int(q) for q in s4d['escalate']]
            b = ['A fourth stage of the perceptron ladder (2,268 grid points per unit on the reduced features, networks up to (1280, 640) and (640, 320, 160), patience up to 800 '
                 'epochs; the stage defined for 4 to 16 qubits) was run as a sensitivity check on four seeds per encoder (0, 1, 10 and 11, fixed in advance by position) at '
                 + lst(done4) + f' qubits, {len(u4)} units.',
                 'With the stage 4 perceptron among the candidates the lead of the quantum SVM over the best classical model on these seeds is '
                 + '; '.join(f"{per_size(m, 'lead20')} qubits with {MNAME[m]}" for m in MODELS) + ', against '
                 + '; '.join(f"{per_size(m, 'lead19')} with {MNAME[m]}" for m in MODELS) + ' with the stored ladder on the same seeds.']
            if not s4d['screen_complete_16_20_24']:
                b.append('The check at 16, 20 and 24 qubits is not complete and the escalation rule has not been read.')
            elif esc4:
                b.append('The escalation rule fixed in advance asks for the stage on all 20 seeds at ' + lst(esc4) + ' qubits (the lead with the longer ladder is below three '
                         'quarters of the lead with the stored ladder for an encoder, or the lead at 20 or 24 qubits is no longer above the lead at 16 qubits).')
            else:
                b.append('No clause of the escalation rule fixed in advance fires at 16, 20 or 24 qubits: the lead with the longer ladder stays at or above three quarters of the '
                         'lead with the stored ladder for both encoders at every size, and the lead at 20 and at 24 qubits stays above the lead at 16 qubits.')
            b.append(f"The stage changed the perceptron's best cross-validated accuracy by {sg(float(u4.s4_cv_gain.mean()))} and its test accuracy by "
                     f"{sg(float(u4.s4_acc_change.mean()))} on average over the units (another pick in {int(u4.s4_pick_changed.sum())} of {len(u4)}); its pick sits at the longest "
                     f"patience (800 epochs) in {fx(float(u4.pick_at_patience_800.mean()), 2)} and in the largest network class in "
                     f"{fx(float(u4.pick_in_the_largest_networks.mean()), 2)} of the units"
                     + (', so we still do not claim that the perceptron is tuned to its optimum.' if max(float(u4.pick_at_patience_800.mean()),
                                                                                                         float(u4.pick_in_the_largest_networks.mean())) > 0.10 else '.'))
            b.append('With four seeds per encoder this is a description: no paired test can be read (the smallest two-sided p is 0.125). The outcome by the rule fixed in '
                     'advance, read with the stored ladder on all 20 seeds, is the one stated above.')
            ps += ['## Sentence block of the stage 4 check (amendment 8; separate from the sentence above, not part of the wording fixed in advance)', '', ' '.join(b), '']
    with open(os.path.join(D, 'paper_sentence.md'), 'w') as f:
        f.write('\n'.join(ps))

    # ------------------------------------------------------------------ README
    R = ['# Favourable regime beyond 16 qubits: does the engineered-label lead of the two-repetition map keep growing?', '',
         f'**Status.** {status}', '',
         'Design, gates, rule and the wording of each outcome: `RUNBOOK.md` (committed and pushed before the first production job). This file is written by '
         '`flq_readme.py` from the tracked CSV files of this folder.', '',
         '## 1. Outcome by the rule fixed in advance', '']
    if H is None:
        R += ['The headline outcome is not computed: the qubit counts 20 and 24 are not both complete (complete: ' + ', '.join(str(q) for q in qs_new) + ').', '']
    else:
        R += [f'**Headline (read on 20 and 24 qubits, the stored quantum grid): {H if H not in WORDS else H + ": " + WORDS[H]}.**', '']
        R += [table(['encoder', 'qubits', 'outcome', 'lead, seeds 0 to 9', 'lead, seeds 10 to 19', 'lead, seeds 0 to 19', 'reading 0 to 9 / 10 to 19',
                     'above the stored lead at 16 in both seed sets', 'share of the stored lead at 16', 'kernel concentrated'],
                    [[MNAME[m], q, c['outcome'], sg(c['lead']['s0-9']), sg(c['lead']['s10-19']), sg(c['lead']['s0-19']), f"{c['reading']['s0-9']} / {c['reading']['s10-19']}",
                      'yes' if all(c['above_the_stored_lead_at_16'].values()) else 'no', fx(c['ratio_to_the_stored_lead_at_16'], 2),
                      'yes' if dec['concentrated'].get(m, {}).get(str(q)) else 'no']
                     for m in MODELS for q in qs_new for c in [dec['per_qubit_count'][m][str(q)]]]), '']
        R += ['Stored lead at 16 qubits (after all controls): ' + '; '.join(
            f"{MNAME[m]} {sg(dec['stored_lead_at_16'][m]['s0-9'])} / {sg(dec['stored_lead_at_16'][m]['s10-19'])} / {sg(dec['stored_lead_at_16'][m]['s0-19'])} (seeds 0 to 9 / 10 to 19 / 0 to 19)"
            for m in MODELS) + '.', '']
        H2 = dec['headline_after_the_widening_rule'].get('both encoders')
        R += [f'After the widening rule of the quantum C grid (section 4) the headline is: {H2}.' + (' The two readings agree.' if H2 == H else ' The two readings differ; both stand, neither replaces the other.'), '']
        nr = [f'{MNAME[m]} at {q} qubits' for m in MODELS for q in qs_new if not dec['per_qubit_count'][m][str(q)]['replicated_on_the_second_seed_set']]
        if nr:
            R += ['Reading not replicated on the second set of seeds (the two sets of ten seeds give different readings): ' + '; '.join(nr) + '.', '']
    R += ['## 2. The full series of the lead, 4 to ' + str(max(qs_all)) + ' qubits', '',
          'Lead = test accuracy of the quantum SVM (no iteration cap) minus test accuracy of the best classical model, the best of 19 tuned candidates per unit by '
          'cross-validated accuracy on the training rows. "stored" rows are computed from `results/2026-11_favourable_regime_svm_converged/combined_per_seed.csv` '
          'and equal its combined table; "this run" rows are new. Test: exact two-sided paired sign-flip test over the seeds; adjusted p = 12 x p (the stored upper bound of '
          'the Holm p in the family of 12 feature maps); ahead or behind = adjusted p below 0.05.', '']
    for m in MODELS:
        R += [f'### {MNAME[m]}', '', series_table(m), '']
    rows = []
    for q in qs_all:
        c = [cell(BEST, m, q, 's0-19') for m in MODELS]
        if any(x is None for x in c):
            continue
        rows.append([q, c[0].source] + [v for x in c for v in (fx(float(x.mean_quantum)), fx(float(x.mean_comparator)), sg(float(x.lead)))])
    R += ['### Where the lead comes from: accuracy of the two sides', '',
          'Mean test accuracy over the 20 seeds (`series.csv`, columns `mean_quantum` and `mean_comparator`). The labels are built from the kernel at each qubit count, so '
          'every row is a different label set.', '',
          table(['qubits', 'values'] + [f'{MNAME[m]}: {x}' for m in MODELS for x in ('quantum SVM', 'best classical model', 'lead')], rows), '']
    if tsz is not None and len(tsz):
        R += ['### The task the classical models see', '',
              'The classical candidates on the reduced features see as many features as there are qubits (the embedding reduced by PCA to that dimension); the candidates '
              'on the full embedding see the standardised embedding. Rows per unit, smallest to largest over the 20 seeds (`task_size.csv`).', '',
              table(['encoder', 'qubits', 'values', 'dimension of the reduced features', 'units', 'training rows', 'test rows'],
                    [[MNAME[r.model], int(r.q), r.source, int(r.dimension_of_the_reduced_features), int(r.n_units),
                      f'{int(r.n_train_min)} to {int(r.n_train_max)}' if int(r.n_train_min) != int(r.n_train_max) else int(r.n_train_min),
                      'n/a' if pd.isna(r.n_test_min) else (f'{int(r.n_test_min)} to {int(r.n_test_max)}' if int(r.n_test_min) != int(r.n_test_max) else int(r.n_test_min))]
                     for _, r in tsz.sort_values(['model', 'q']).iterrows()]), '']
    R += ['## 3. Concentration of the kernel', '',
          'Training Gram matrix of each unit (rounded to 8 decimals as the stored path), mean over the seeds. Units at 4 to 16 qubits were recomputed here with the matrix '
          'product state routine for the series; the stored geometry table is printed beside them. "Concentrated" = mean off-diagonal entry below 0.01 or more than half '
          'of the off-diagonal entries below 0.001 (thresholds fixed in the runbook). The stored quantum grid has no bandwidth dimension, so no bandwidth was tuned.', '',
          conc_table(), '']
    R += ['## 4. Grid-end shares of the picks', '', edge_table(), '']
    if ext is not None:
        R += ['Widening rule of the quantum C grid (an end selected in more than 10 percent of the 40 units of a qubit count is moved out by two decades, at most three '
              'times; selection by cross-validated accuracy on the training rows only):', '',
              table(['qubits', 'stage', 'lowest C', 'highest C', 'share at the lower end', 'share at the upper end', 'stage read'],
                    [[int(r.q), int(r.stage), f'{r.C_lowest:g}', f'{r.C_highest:g}', fx(r.share_at_lower_end, 3), fx(r.share_at_upper_end, 3), 'yes' if int(r.stage_read) else '']
                     for _, r in ext.iterrows()]), '']
        rows = []
        for m in MODELS:
            for q in qs_new:
                rows.append([MNAME[m], q] + [sg(lead(BEST, m, q, ss)) for ss in ('s0-9', 's10-19', 's0-19')] + [sg(lead(BEXT, m, q, ss)) for ss in ('s0-9', 's10-19', 's0-19')])
        R += [table(['encoder', 'qubits', 'lead, stored grid, seeds 0 to 9', '10 to 19', '0 to 19', 'lead after the widening rule, seeds 0 to 9', '10 to 19', '0 to 19'], rows), '']
        if edge is not None:
            e = edge[edge.scope == 'both encoders']
            R += [f"Picks of the stored grid found again as stage 0 of the ladder: {int(e.ladder_stage_0_pick_equals_stored_grid_pick.sum())} of {int(e.n_units.sum())} units; "
                  f"picks changed by the widening rule: {int(e.quantum_pick_changed_by_the_widening_rule.sum())}.", '']
    if picks is not None:
        p = picks[(picks.scope == 'both encoders') & (picks.picked > 0)].sort_values(['q', 'picked'], ascending=[True, False])
        R += ['## 5. Which candidate is the best classical model', '',
              table(['qubits', 'candidate', 'picked in units (of 40)', 'mean test accuracy of the candidate'],
                    [[int(r.q), r.candidate, int(r.picked), fx(r.mean_test_acc)] for _, r in p.iterrows()]), '']
    R += ['## 6. Gates before production', '']
    if gates is not None:
        g = gates.copy()
        g['value_num'] = pd.to_numeric(g.value, errors='coerce')

        def gmax(mask, quant):
            s = g[mask & (g.quantity == quant)].value_num
            return float(s.max()) if len(s) else float('nan')
        new = g.gate.str.startswith('new kernel code')
        R += [f"Kernel agreement at 16 qubits (new state-vector code against the stored kernel code, same node, same features, unrounded entries, tolerance 1e-10): "
              f"{int(g[new & (g.quantity == 'gate_max_abs_new_kernel_vs_stored_code')].shape[0])} stored units, largest |difference| "
              f"{ex(gmax(new, 'gate_max_abs_new_kernel_vs_stored_code'))}; rounded entries that differ: {int(g[new & (g.quantity == 'gate_n_rounded_entries_differ_new_vs_stored_code')].value_num.sum())}; "
              f"label rows that differ from the labels of the stored kernel code: {int(g[new & (g.quantity == 'gate_label_rows_differ_new_kernel_vs_stored_code')].value_num.sum())}, "
              f"from the labels kept by the stored run: {int(g[new & (g.quantity == 'gate_label_rows_differ_new_kernel_vs_stored_svm_run')].value_num.sum())}.", '']
        rows = []
        for (gate, m, q), s in g[~new].groupby(['gate', 'model', 'q']):
            d = dict(zip(s.quantity, s.value))
            rows.append([gate, MNAME.get(m, m), int(q), d.get('n_pairs_sample', ''), ex(pd.to_numeric(d.get('sample_max_abs_chi4_vs_exact'), errors='coerce')),
                         ex(pd.to_numeric(d.get('full_max_abs_chi4_vs_exact'), errors='coerce')), ex(pd.to_numeric(d.get('sample_max_abs_chi8_vs_chi4'), errors='coerce')),
                         ex(pd.to_numeric(d.get('full_max_abs_chi8_vs_chi4'), errors='coerce')), ex(pd.to_numeric(d.get('sample_max_abs_chi2_vs_chi4'), errors='coerce')),
                         ex(pd.to_numeric(d.get('discarded_weight_chi4_max'), errors='coerce')), d.get('exact_by', d.get('full_exact_by', '')),
                         'passed' if int(s.passed.iloc[0]) == 1 else 'FAILED'])
        R += [table(['gate', 'encoder', 'qubits', 'pairs in the sample', 'bond 4 vs exact, sample', 'bond 4 vs exact, full kernel', 'bond 8 vs bond 4, sample',
                     'bond 8 vs bond 4, full kernel', 'bond 2 vs bond 4 (control, must differ)', 'discarded weight at bond 4', 'exact kernel by', 'result'], rows), '']
    if smoke is not None:
        R += ['Reproduction of stored units at 16 qubits with the full pipeline of this folder, on the features kept by the stored run with no iteration cap '
              '(`smoke_reproduction.csv`; equal = CV accuracy and test accuracy equal to 1e-12):', '']
        rows = []
        for cand, s in smoke.groupby('candidate', sort=False):
            if cand.startswith('best classical model of the 19'):
                continue
            rows.append([cand, s.stored_table.iloc[0], len(s), int(s['equal_1e-12'].sum()), ex(float(s.absdiff_cv_acc.max())), ex(float(s.absdiff_test_acc.max()))])
        R += [table(['quantity or candidate', 'stored table', 'units', 'units equal', 'largest |difference| CV accuracy', 'largest |difference| test accuracy'], rows), '']
        b = smoke[smoke.candidate.str.startswith('best classical model of the 19')]
        if len(b):
            R += ['Best classical model of the 19 per stored unit: ' + '; '.join(
                f"{MNAME[r.model]} seed {int(r.seed)}: {r.candidate[len('best classical model of the 19 '):]}, test accuracy {fx(r.test_acc)} (stored {fx(r.stored_test_acc)})"
                for _, r in b.iterrows()) + '.', '']
    if smlp is not None:
        R += [table(['check', 'encoder', 'seed', 'points compared', 'points equal in all five folds', 'largest |difference| of a fold accuracy'],
                    [[r.check, MNAME[r.model], int(r.seed), int(r.n_points_compared), int(r.n_points_equal_in_all_five_folds), ex(float(r.max_abs_diff_fold_accuracy))]
                     for _, r in smlp.iterrows()]), '']
    if smoke is not None and smlp is not None:
        # the reproduction difference at 16 qubits, stated per stored unit (asked for after part 1; every number from the two smoke tables)
        def srow(m, s, cand):
            x = smoke[(smoke.model == m) & (smoke.seed == s) & (smoke.candidate.str.startswith(cand))]
            return x.iloc[0] if len(x) else None
        rows, n_exact, n_both, dmax = [], 0, 0, 0.0
        for (m, s), _ in smoke.groupby(['model', 'seed'], sort=False):
            p, b, qv = srow(m, s, 'pca:mlp_widest_stage'), srow(m, s, 'best classical model of the 19'), srow(m, s, 'quantum SVM, no cap')
            if p is None or b is None or qv is None:
                continue
            pt = smlp[(smlp.model == m) & (smlp.seed == s) & smlp.check.str.startswith('perceptron, pca: fits of this run')]
            pts = f'{int(pt.n_points_equal_in_all_five_folds.iloc[0])} of {int(pt.n_points_compared.iloc[0])}' if len(pt) else 'n/a'
            n_exact += int(p['equal_1e-12'])
            n_both += int('(pick: pca:mlp_widest_stage; stored pick: pca:mlp_widest_stage)' in str(b.candidate))
            dmax = max(dmax, float(b.absdiff_test_acc))
            rows.append([MNAME[m], int(s), pts, f'{fx(p.cv_acc)} / {fx(p.stored_cv_acc)}', f'{fx(p.test_acc)} / {fx(p.stored_test_acc)}',
                         f'{fx(b.test_acc)} / {fx(b.stored_test_acc)}', f'{fx(qv.test_acc)} / {fx(qv.stored_test_acc)}',
                         f'{sg(float(qv.test_acc) - float(b.test_acc))} / {sg(float(qv.stored_test_acc) - float(b.stored_test_acc))}'])
        R += [f'**Reproduction difference at 16 qubits, per stored unit.** The quantum SVM with no cap is the stored one in all {len(rows)} units. The perceptron of the widest '
              f'stage on the reduced features, which is the best classical model in both runs in {n_both} of {len(rows)} units, is the stored one in {n_exact} of {len(rows)} units; '
              'in the others its fits differ from the stored fits and the test accuracy of the best classical model of the unit differs by up to '
              f'{fx(dmax)}. On one CPU model the stored staged code and the single pass of this folder give identical fits (table above), so the difference is not one '
              'of procedure: the reduced features kept by the two stored runs differ in their last digits in those units (runbook, amendment 5), and the perceptron is '
              'sensitive to them. For this run it means that the lead of a single unit carries noise of this size from the build of its features; leads are read as means '
              'over ten or twenty seeds, each unit with one feature build used by all its arms. Values are "this run / stored".', '',
              table(['encoder', 'seed', 'perceptron points equal in all five folds', 'perceptron CV accuracy', 'perceptron test accuracy',
                     'best classical model of the 19, test accuracy', 'quantum SVM, test accuracy', 'lead of the unit'], rows), '']
    if kchk is not None:
        R += ['## 7. Kernel checks in production (every unit)', '',
              table(['encoder', 'qubits', 'units', 'kernel by', 'state vectors on', 'units within 1e-10', 'largest |difference| between routines',
                     'largest discarded weight', 'rounded entries that differ (state vectors vs matrix product state, all units)',
                     'units with state vectors on a sample of pairs (largest |difference|)', 'units with a full state-vector kernel after the build (largest |difference|)',
                     'degenerate labels', 'CPU models of the build'],
                    [[MNAME[r.model], int(r.q), int(r.n_units), r.kernel_by, r.state_vectors_on if isinstance(r.state_vectors_on, str) else '', int(r.units_within_tolerance),
                      ex(r.largest_difference_between_routines), ex(r.largest_discarded_weight),
                      'n/a' if pd.isna(r.rounded_entries_that_differ_state_vector_vs_mps) else int(r.rounded_entries_that_differ_state_vector_vs_mps),
                      f'{int(r.units_with_state_vectors_on_a_sample_of_pairs)} ({ex(r.largest_state_vector_sample_vs_mps)})',
                      f'{int(r.units_with_full_state_vector_check_after_the_build)} ({ex(r.largest_full_state_vector_vs_mps_after_the_build)})',
                      int(r.degenerate_units), r.cpu_models_build] for _, r in kchk.iterrows()]), '']
    R += ['**Exact state vectors on CPUs for a sample of pairs at 28 and 32 qubits (amendment 10).** No GPU job of this run ever started, and the optional gate with '
          'exact state vectors at 28 qubits on a GPU was withdrawn (the GPU share of the account is small and other projects wait on it). In its place: for a few units, '
          'training rows drawn at random and all pairs among them, exact state vectors on CPUs compared with the matrix product state of bond dimension 4 computed again on '
          'the same rows (unrounded entries; tolerance 1e-10, the tolerance of the gates), with the tensor network of the circuit, and, after rounding to 8 decimals, with '
          'the stored kernel of the unit that the fits used. At 28 qubits the states come from the exact routine of the gates; a memory-lean form of the same computation, '
          'written for 32 qubits where one state is 69 GB, is run on the same pairs beside it.', '']
    if svs is not None and len(svs):
        R += [table(['encoder', 'qubits', 'seed', 'rows', 'pairs', 'exact routine', 'largest |difference| to the matrix product state', 'to the tensor network of the circuit',
                     'rounded entries that differ from the stored kernel (of twice the pairs)', 'largest |difference| to the stored kernel after rounding',
                     'memory-lean form against the routine of the gates', 'smallest and largest entry of the sample', 'within the tolerance', 'CPU model', 'seconds'],
                    [[MNAME[r.model], int(r.q), int(r.seed), int(r.n_rows), int(r.n_pairs), r.routine, ex(float(r.max_abs_state_vector_vs_mps)),
                      ex(float(r.max_abs_state_vector_vs_tensor_network)), int(r.n_rounded_entries_differ_state_vector_vs_stored_kernel),
                      ex(float(r.max_abs_rounded_state_vector_vs_stored_kernel)), 'n/a' if pd.isna(r.lean_max_abs_vs_sv_states_cpu) else ex(float(r.lean_max_abs_vs_sv_states_cpu)),
                      f'{float(r.smallest_entry_of_the_sample):.4f} / {float(r.largest_entry_of_the_sample):.4f}', 'yes' if int(r.within_tolerance) else 'NO: EXCEEDED',
                      r.cpu_model, fx(float(r.sec), 0)] for _, r in svs.sort_values(['q', 'model', 'seed']).iterrows()]), '']
        bad = svs[svs.within_tolerance == 0]
        if len(bad):
            R += ['**The tolerance is exceeded** at ' + ', '.join(sorted({f'{int(q)} qubits' for q in bad.q})) + ': exact state vectors on a sample of pairs do not confirm the '
                  'matrix-product-state kernel there to the tolerance. The leads at that size stay in the tables with this statement beside them.', '']
        if not (svs.q == 32).any():
            R += [sv_note if sv_note else 'At 32 qubits no exact state vector has been computed in this run so far.', '']
    else:
        R += ['No unit of this check is finished yet.', '']
    if caps is not None:
        R += ['## 8. Iteration caps of the SVMs', '',
              table(['qubits', 'arm', 'CV fits', 'at the stored cap', 'not ended within 7,200 s without a cap', 'picks changed by removing the cap',
                     'selection B differs from A (units)', 'longest fit without a cap (s)'],
                    [[int(r.q), r.arm, int(r.cv_fits), int(r.cv_fits_at_the_stored_cap), int(r.cv_fits_not_ended_without_cap), int(r.pick_changed_by_removing_the_cap),
                      int(r.selection_B_differs_from_A), fx(r.longest_fit_without_cap_sec, 0)] for _, r in caps.iterrows()]), '']
    if cost is not None:
        tot = cost.groupby('arm').cpu_hours.sum()
        R += ['## 9. Cost', '', f'CPU hours of the fits (seconds of an arm times its CPUs, summed over the complete units): {fx(float(cost.cpu_hours.sum()), 0)} in total; by arm: '
              + '; '.join(f'{k} {fx(float(v), 0)}' for k, v in tot.items()) + '. CPU models of the fits: ' + '; '.join(sorted({x for s in cost.cpu_models for x in str(s).split('; ')})) + '.', '']
    if rec is not None:
        R += ['## 10. Independent recount', '', f"`flq_recount.py` (written from scratch, reads the part files, imports no aggregation code): {int(rec.agree.sum())} of {len(rec)} items agree.", '']
    if (grow is not None and len(grow)) or (lad is not None and len(lad)):
        R += ['## 11. Descriptive tables added after part 1 had been seen (not part of the rule)', '',
              'Added on 21 Nov 2026 under amendment 7 of the runbook, after the tables of 20 and 24 qubits had been seen. They are descriptive and unadjusted; the outcome of '
              'section 1 is read by the rule fixed in advance and does not depend on them.', '']
    if grow is not None and len(grow):
        R += ['**Growth of the lead between qubit counts, paired by seed.** The rule of section 1 compares the mean lead at a qubit count with the stored mean lead at 16 '
              'qubits. Here the lead of each seed at the later qubit count is set against the lead of the same seed (same images) at the earlier one: mean difference, '
              'seeds whose lead went up, stayed equal or went down, and the exact two-sided sign-flip p of the mean difference, not adjusted. The labels of the two qubit '
              'counts are different label sets.', '',
              table(['encoder', 'from qubits', 'to qubits', 'seeds', 'lead at the earlier count', 'lead at the later count', 'difference', 'seeds up / equal / down', 'unadjusted p'],
                    [[MNAME[r.model], int(r.q_earlier), int(r.q_later), {'s0-9': '0 to 9', 's10-19': '10 to 19', 's0-19': '0 to 19'}[r.seedset], sg(r.lead_at_the_earlier_q),
                      sg(r.lead_at_the_later_q), sg(r.difference), f'{int(r.seeds_up)} / {int(r.seeds_equal)} / {int(r.seeds_down)}',
                      ex(r.p_two_sided_unadjusted) if float(r.p_two_sided_unadjusted) < 0.0001 else fx(r.p_two_sided_unadjusted)]
                     for _, r in grow.iterrows()]), '']
        g16 = grow[(grow.q_earlier == 16) & (grow.seedset != 's0-19')]
        if len(g16):
            w = g16.loc[g16.difference.idxmin()]
            R += [f'Smallest margin of a mean lead over the stored mean at 16 qubits in a set of ten seeds: {sg(w.difference)} ({MNAME[w.model]}, {int(w.q_later)} qubits, seeds '
                  f"{'0 to 9' if w.seedset == 's0-9' else '10 to 19'}; {int(w.seeds_up)} seeds up, {int(w.seeds_down)} down).", '']
    if lad is not None and len(lad):
        def sh(x):
            return 'n/a' if pd.isna(x) else fx(float(x), 3)
        R += ['**The perceptron of the widest stored stage on the reduced features.** It is the best classical model in most units (section 5). The table shows where its pick '
              'sits in the stored ladder (an end of the ladder: the longest patience, 400 epochs; the largest networks, (1024, 512) and (512, 256, 128); the highest and lowest '
              'learning rate, 0.1 and 0.0001) and what the stored stages add to its best CV accuracy. The last row group is the stored run at 4 to 16 qubits at its last stage, '
              'from its tracked files. A ladder that still gains at its last stage, or whose ends are still selected, may gain again with a further stage; the stored ladder '
              'was fixed before production (runbook, section 5.3) and no further stage is part of the tables above.', '',
              table(['source', 'scope', 'qubits', 'units', 'units where it is the best classical model', 'pick at the longest patience', 'pick in the largest networks',
                     'pick at the highest learning rate', 'pick at the lowest learning rate', 'best CV accuracy up to stage 0 / 1 / 2 / 3', 'CV gain from stage 2 to 3',
                     'units where stage 3 raises the best CV'],
                    [[r.source, r.scope if r.scope == 'both encoders' else MNAME[r.scope], r.qubits, int(r.n_units),
                      'n/a' if pd.isna(r.units_where_it_is_the_best_classical_model) else int(r.units_where_it_is_the_best_classical_model),
                      sh(r.share_pick_at_the_longest_patience), sh(r.share_pick_in_the_largest_networks), sh(r.share_pick_at_the_highest_learning_rate),
                      sh(r.share_pick_at_the_lowest_learning_rate),
                      'n/a' if pd.isna(r.best_cv_acc_stage_0) else ' / '.join(fx(float(r[c])) for c in ['best_cv_acc_stage_0', 'best_cv_acc_up_to_stage_1', 'best_cv_acc_up_to_stage_2', 'best_cv_acc_up_to_stage_3']),
                      sg(float(r.cv_gain_stage_2_to_3)), 'n/a' if pd.isna(r.units_where_stage_3_raises_the_best_cv) else int(r.units_where_stage_3_raises_the_best_cv)]
                     for _, r in lad.iterrows()]), '']
    if s4s is not None and s4d is not None and len(s4s):
        def yn(x):
            return 'n/a' if pd.isna(x) else ('FIRES' if int(x) == 1 else 'no')

        def f3(x):
            return 'n/a' if pd.isna(x) else fx(float(x), 3)
        done = [int(q) for q in s4d['sizes_with_all_eight_units']]
        R += ['## 12. Sensitivity check: a fourth stage of the perceptron ladder on four seeds (amendment 8)', '',
              'Post hoc, asked for after part 1 was reported; defined in amendment 8 of the runbook, which was committed before any of its fits. It does not change the outcome '
              'of section 1, which is read by the rule fixed in advance on the stored grids. The best classical model is the perceptron in most units and its stored ladder ends '
              'with its ends still selected (section 11), so the ladder is taken one stage further: stage 4 as the run on 4 to 16 qubits defines it '
              '(`results/2026-11_favourable_regime_comparators_mlp_stage4_subset`): 2,268 grid points per unit on the reduced features, networks up to (1280, 640) and '
              '(640, 320, 160), patience up to 800 epochs, 378 fits per fold, each run from its start; a point of stages 0 to 3 keeps its stored value. Units: seeds 0, 1, 10 '
              'and 11 (the first two of each seed set, fixed by position) for both encoders at each qubit count. **With four seeds per encoder this is a description: no paired '
              'test can be read (the smallest two-sided p is 0.125).**', '',
              'At 20 qubits and above the unit is the unit of this run. At 16 qubits the quantum SVM and the best of the 19 candidates are the stored values of the combined '
              'table (`results/2026-11_favourable_regime_svm_converged/combined_per_seed.csv`), and the perceptron points, stored and new, come from the feature build of the '
              'stored perceptron run (`work/qcp_mlp_work/units`), not from the build of the stored SVM run with no cap, whose feature files are no longer on the pool.', '',
              'Sizes with all eight units finished: ' + (', '.join(str(q) for q in done) if done else 'none yet') + '. "19" = the 19 candidates of the tables above; "20" = the '
              'same plus the stage 4 perceptron, placed after the two stage 3 perceptron candidates in the order of the selection.', '']
        rows = []
        for _, r in s4s[s4s.scope.isin(MODELS)].sort_values(['scope', 'q']).iterrows():
            rows.append([MNAME[r.scope], int(r.q), int(r.n_units), sg(r.lead19), sg(r.lead20), 'n/a' if pd.isna(r.ratio_lead20_to_lead19) else fx(float(r.ratio_lead20_to_lead19), 2),
                         sg(r.lead19_on_all_20_seeds), f'{int(r.units_ahead_with_19)} / {int(r.units_ahead_with_20)}', int(r.units_where_the_stage4_perceptron_is_the_best_of_20),
                         yn(r['clause1_ratio_below_0.75']), sg(r.lead19_minus_lead19_at_16) if not pd.isna(r.lead19_minus_lead19_at_16) else 'n/a',
                         sg(r.lead20_minus_lead20_at_16) if not pd.isna(r.lead20_minus_lead20_at_16) else 'n/a', yn(r.clause2_lead20_not_above_lead20_at_16)])
        R += ['**The lead on the four seeds, with 19 and with 20 candidates.**', '',
              table(['encoder', 'qubits', 'units', 'lead, 19 candidates', 'lead, 20 candidates', 'ratio', 'lead on all 20 seeds, 19 candidates', 'units ahead with 19 / with 20',
                     'units where the stage 4 perceptron is the best of 20', 'clause 1 (ratio below 0.75)', 'lead minus lead at 16 qubits, 19 candidates',
                     'lead minus lead at 16 qubits, 20 candidates', 'clause 2 (not above the lead at 16 with 20 candidates)'], rows), '']
        esc = [int(q) for q in s4d['escalate']]
        if not s4d['screen_complete_16_20_24']:
            R += ['The screen at 16, 20 and 24 qubits is not complete; the clauses are read only on sizes whose eight units are finished.', '']
        elif esc:
            R += ['**The screen asks for all 20 seeds at ' + ', '.join(str(q) for q in esc) + ' qubits** (clause 1: the lead with 20 candidates is below three quarters of the lead '
                  'with 19 for an encoder; clause 2: the lead at 20 or 24 qubits with 20 candidates is not above the lead at 16 qubits with 20 candidates for an encoder, which '
                  f"escalates that size and 16 qubits). Estimated cost: {fx(float(s4d['cpu_hours_of_the_escalation_estimate']), 0)} CPU hours "
                  f"({int(s4d['further_units_per_escalated_size'])} further units per size at {fx(float(s4d['cpu_hours_per_unit_measured']), 1)} CPU hours per unit). "
                  'By amendment 8 the escalation is started only after the coordinator has answered.', '']
        else:
            R += ['**No clause of the escalation rule fires at 16, 20 or 24 qubits**: with the stage 4 perceptron among the candidates the lead on the four seeds stays at or above '
                  'three quarters of the lead with the stored ladder for both encoders at every size, and the lead at 20 and at 24 qubits stays above the lead at 16 qubits. The '
                  'subset is the reported result of the check.', '']
        rows = []
        for _, r in s4s.sort_values(['scope', 'q']).iterrows():
            rows.append([r.scope if r.scope == 'both encoders' else MNAME[r.scope], int(r.q), int(r.n_units), sg(r.perceptron_cv_gain_stage_3_to_4),
                         sg(r.perceptron_test_acc_change_stage_3_to_4), int(r.units_with_another_pick),
                         f'{int(r.units_test_acc_higher)} / {int(r.units_test_acc_equal)} / {int(r.units_test_acc_lower)}', f3(r.share_pick_at_patience_800),
                         f3(r.share_pick_in_the_largest_networks), f3(r.share_pick_at_the_highest_learning_rate), f3(r.share_pick_at_the_highest_alpha),
                         f'{f3(r.share_pick_at_patience_10)} / {f3(r.share_pick_in_the_smallest_network)} / {f3(r.share_pick_at_the_lowest_learning_rate)} / {f3(r.share_pick_at_alpha_zero)}',
                         fx(float(r.cpu_hours_per_unit), 1), int(r.cv_fits_at_the_epoch_limit), ex(float(r.largest_difference_of_a_stored_point_fitted_again)), r.cpu_models_of_the_fits])
        R += ['**The perceptron from stage 3 to stage 4, and where its pick sits** (no rule attached; an upper end of the stage 4 ladder is a patience of 800 epochs, the '
              'network class (1280, 640) and (640, 320, 160), a learning rate of 0.1, an alpha of 10).', '',
              table(['scope', 'qubits', 'units', 'best CV accuracy, stage 4 minus stage 3', 'test accuracy, stage 4 minus stage 3', 'units with another pick',
                     'units with test accuracy higher / equal / lower', 'pick at patience 800', 'pick in the largest networks', 'pick at the highest learning rate',
                     'pick at the highest alpha', 'pick at a lower end: patience 10 / smallest network / lowest learning rate / alpha 0', 'CPU hours of the fits per unit',
                     'CV fits at the epoch limit', 'largest difference of a stored point fitted again (fold accuracy)', 'CPU models of the fits'], rows), '']
        if s4x is not None and len(s4x):
            R += ['**The eight units at 16 qubits against the run on 4 to 16 qubits** (the same units, features and stage; its tracked table read only).', '',
                  table(['encoder', 'seed', 'same stage 4 pick', 'pick, this run (alpha, network, learning rate, patience)', 'pick, other run', 'stage 4 CV accuracy, this run / other run',
                         'stage 4 test accuracy, this run / other run', 'lead with 20 candidates, this run / other run', 'lead with 19 candidates, this run / other run',
                         'new points, this run / other run', 'CPU models of the fits, this run', 'host of the fits, other run'],
                        [[MNAME[r.model], int(r.seed), 'yes' if int(r.same_stage4_pick) else 'no', r.pick_this_run, r.pick_other_run,
                          f'{fx(float(r.s4_cv_acc_this_run))} / {fx(float(r.s4_cv_acc_other_run))}', f'{fx(float(r.s4_acc_this_run))} / {fx(float(r.s4_acc_other_run))}',
                          f'{sg(float(r.lead20_this_run))} / {sg(float(r.lead20_other_run))}', f'{sg(float(r.lead19_this_run))} / {sg(float(r.lead19_other_run))}',
                          f'{int(r.n_new_points_this_run)} / {int(r.n_new_points_other_run)}', r.cpu_models_this_run, r.host_other_run] for _, r in s4x.iterrows()]), '',
                  f"Same stage 4 pick in {int(s4x.same_stage4_pick.sum())} of {len(s4x)} units; largest |difference| of the stage 4 CV accuracy {fx(float(s4x.absdiff_s4_cv_acc.max()))}, "
                  f"of the stage 4 test accuracy {fx(float(s4x.absdiff_s4_acc.max()))}, of the lead with 20 candidates {fx(float(s4x.absdiff_lead20.max()))}. The two runs fitted the new "
                  'points on different nodes; a difference is the run-to-run noise of the perceptron on the reduced features.', '']
        if s4r is not None:
            R += [f"Independent recount of the screen (`flq_stage4_recount.py`, written from scratch, from the part files): {int(s4r.agree.sum())} of {len(s4r)} items agree.", '']
    R += ['## 13. What this run does not show', '',
          '- The labels are built from the quantum kernel at each qubit count, so they change with the qubit count; the series compares the lead on different label sets.',
          '- One feature map, two encoders, simulation without noise; no hardware and no shot noise.',
          '- The classical candidates are tuned on the stored grids; the perceptron grid is the stored third widening stage, which was fixed from the picks at 4 to 16 qubits '
          'and is not tuned to its optimum.',
          '- Tuned picks are not bit-reproducible between CPU types (the reduced features differ at about 1e-5 between node families); every unit was built once and all its '
          'arms use the same stored features.',
          '- Seeds 10 to 19 share about 48 percent of their images with seeds 0 to 9, so the two sets of ten seeds are not independent replications.', '',
          '## 14. Draft sentence for the paper', '', sentence, '',
          '## 15. Files', '',
          '`RUNBOOK.md`, `REPRODUCE.md`, `paper_sentence.md`, `jobs_submitted.txt`, `checksums.md5`; code `flq_kernels.py`, `flq_run.py`, `flq_gate.py`, `flq_aggregate.py`, '
          '`flq_recount.py`, `flq_readme.py`, `flq_verify.py`, `flq_stage4.py`, `flq_stage4_agg.py`, `flq_stage4_recount.py`, `flq_cpu.sbatch`, `flq_gpu.sbatch`, `flq_multi.sbatch`, `flq_checksums.sh`; unit and task lists `units_*.txt`, '
          '`gate_tasks.txt`, `work_tasks.txt`, `agg_tasks.txt`, `gpu_tasks_*.txt`, `verify_tasks.txt`; tables `per_seed.csv` (one row per unit), '
          '`series.csv`, `decision.json`, `concentration.csv`, `edge_shares.csv`, `extension.csv`, `picks.csv`, `kernel_checks.csv`, `cap_counts.csv`, `cost.csv`, `gates.csv`, '
          '`smoke_reproduction.csv`, `smoke_perceptron.csv`, `smoke_units.csv`, `recount.csv`, `growth_paired.csv`, `perceptron_ladder.csv`, `outage_check.csv`, '
          '`outage_check_2.csv`, `task_size.csv`, `sv_spot_check.csv` (script `flq_svcheck.py`); of the stage 4 check `stage4_per_unit.csv`, `stage4_screen.csv`, `stage4_decision.json`, `stage4_recount.csv`, `s4_tasks.txt`. '
          'Part files, kernels, features and logs are outside git under '
          '`/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/qtn_large_q`.', '']
    with open(os.path.join(D, 'README.md'), 'w') as f:
        f.write('\n'.join(R))
    print('wrote README.md and paper_sentence.md')
    print(sentence)


if __name__ == '__main__':
    main()
