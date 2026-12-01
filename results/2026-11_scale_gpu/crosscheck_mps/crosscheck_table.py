#!/usr/bin/env python
"""crosscheck_table.py -- rebuild tab:crosscheck_tn (cuTensorNet vs exact MPS kernel) from crosscheck.csv and timing.csv.

Aggregates only.  Usage (preview, changes nothing):
    python crosscheck_table.py --tex FILE [FILE ...]
write the table rows, the caption and (framing draft only) the summary sentence:
    python crosscheck_table.py --tex FILE [FILE ...] --apply [--commit HASH]
Only tasks whose blocks were all computed after the PCA fix (blocks_newpca == blocks_total) enter the table.
"""
import argparse
import io
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def sci(v, digits=2):
    """3.8e-05 -> $3.8\\times10^{-5}$ ; 9600 -> $9.6\\times10^{3}$"""
    m, e = ('%.*e' % (digits - 1, v)).split('e')
    return '$%s\\times10^{%d}$' % (m, int(e))


def build(d, t):
    t = t.merge(d[['encoder', 'seed', 'q', 'beta', 'blocks_newpca', 'blocks_total', 'train_maxabs', 'test_maxabs', 'pred_identical_frac']],
                on=['encoder', 'seed', 'q', 'beta'])
    clean = t[t.blocks_newpca == t.blocks_total]
    excluded = len(t) - len(clean)
    rows, per_q = [], {}
    for q, g in clean.groupby('q'):
        mx = float(max(g.train_maxabs.max(), g.test_maxabs.max()))
        ident = float(g.pred_identical_frac.min())
        cut = float(g.cutn_ms_per_pair.median())
        mps = float(g.mps_ms_per_pair_needed.median())
        sp = float(g.speedup.median())
        per_q[int(q)] = dict(n=len(g), maxabs=mx, ident=ident, cutn=cut, mps=mps, speedup=sp)
        rows.append('%d & %s & %.3f & %.3g & %s & %s \\\\' % (q, sci(mx), ident, cut, sci(mps), sci(sp)))
    allmax = float(max(clean.train_maxabs.max(), clean.test_maxabs.max()))
    med = float(np.median(np.concatenate([clean.train_maxabs.values, clean.test_maxabs.values])))
    return rows, per_q, dict(n_tasks=len(clean), excluded=excluded, allmax=allmax, med=med,
                             all_identical=bool((clean.pred_identical_frac == 1.0).all()),
                             min_ident=float(clean.pred_identical_frac.min()),
                             sp_lo=min(v['speedup'] for v in per_q.values()), sp_hi=max(v['speedup'] for v in per_q.values()))


def caption_tail(info, per_q):
    n_per = sorted(set(v['n'] for v in per_q.values()))
    return ("500 stratified training rows plus the full test split, seeds 0--2, both encoders (MedSigLIP, RAD-DINO) and both bandwidths "
            "($\\beta=1$, $1/4$): %s tasks per $q$, %d in all (updated 2 Nov 2026; every block computed from identical, seeded-PCA features). "
            "Max abs.\\ diff.: largest absolute kernel-entry difference over the tasks of that $q$. "
            "Predictions: smallest fraction of identical test labels of the balanced SVM trained on either kernel. "
            "Time: median milliseconds per kernel pair over the tasks of that $q$; the cuTensorNet times come from different GPU types (L40S, A100, H100, H200) "
            "and the exact times are the median of 3 timed repeats of 8 CPU processes on one exclusive node, so the speed-up is indicative." % ('/'.join(str(n) for n in n_per), info['n_tasks']))


def summary_sentence(info):
    ident = ('the balanced \\svm{} predicts identical labels on the test split in every one of the %d tasks compared' % info['n_tasks']
             if info['all_identical'] else
             'the balanced \\svm{} predicts at least %.1f\\%% identical test labels in every task' % (100 * info['min_ident']))
    return ('The kernels agree to at most %s in every one of the %d tasks (median %s), %s, and the matrix product state is faster '
            'by about %s to %s per kernel pair.' % (sci(info['allmax']), info['n_tasks'], sci(info['med']), ident, sci(info['sp_lo'], 1), sci(info['sp_hi'], 1)))


def patch_tex(path, rows, cap_tail, sentence, commit, apply_):
    s = io.open(path, encoding='utf-8').read()
    i = s.index('\\label{tab:crosscheck_tn}')
    a = s.index('\\midrule', i) + len('\\midrule')
    b = s.index('\\botrule', a)
    s2 = s[:a] + '\n' + '\n'.join(rows) + '\n' + s[b:]
    # caption: from "500 stratified training rows" (before the label) to "Time: milliseconds per kernel pair."
    c0 = s2.rindex('500 stratified training rows', 0, i)
    c1 = s2.index('Time: milliseconds per kernel pair.', c0) + len('Time: milliseconds per kernel pair.')
    s2 = s2[:c0] + cap_tail + s2[c1:]
    # provenance comment in the current manuscript
    repl = ('% ---- NEW 1 Nov 2026, rebuilt 2 Nov 2026 from all 60 GPU tasks: cuTensorNet vs exact matrix-product-state kernel, results/2026-11_scale_gpu/crosscheck_mps'
            + ((', commit ' + commit + ' on exp/baselines-2026-11') if commit else '') + '. Numbers only, in blue. ----')
    s2 = re.sub(r'% ---- NEW 1 Nov 2026: cuTensorNet \(Lin et al\.\) vs exact matrix-product-state kernel, [^\n]*', lambda m: repl, s2)
    # summary sentence (framing draft)
    pat = re.compile(r'The kernels agree to \$3\.8\\times10\^\{-5\}\$ at \$q=16\$ and better at larger \$q\$, the\nbalanced \\svm\{\} predicts identical labels on the test split in every seed\ncompared, and the matrix product state is faster by about \$6\\times10\^\{3\}\$ to\n\$3\\times10\^\{4\}\$ per kernel pair\.')
    had_sentence = bool(pat.search(s2))
    if had_sentence:
        s2 = pat.sub(lambda m: sentence, s2)
    print('%s: table rows replaced, caption replaced, old summary sentence %s' % (path, 'replaced' if had_sentence else 'not present (table only)'))
    if apply_:
        io.open(path, 'w', encoding='utf-8').write(s2)
    return s2


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--tex', nargs='+', required=True)
    ap.add_argument('--apply', action='store_true')
    ap.add_argument('--commit', default='')
    ap.add_argument('--dir', default=HERE)
    a = ap.parse_args()
    ref = os.path.exists(os.path.join(a.dir, 'timing_reference.csv'))
    d = pd.read_csv(os.path.join(a.dir, 'crosscheck.csv')); t = pd.read_csv(os.path.join(a.dir, 'timing_reference.csv' if ref else 'timing.csv'))
    print('timing source:', 'timing_reference.csv (exclusive node, median of repeats)' if ref else 'timing.csv (comparison job, shared node, noisy)')
    rows, per_q, info = build(d, t)
    print('tasks in the table: %d (excluded because not entirely post-fix: %d)' % (info['n_tasks'], info['excluded']))
    print('\n'.join(rows))
    cap = caption_tail(info, per_q)
    sen = summary_sentence(info)
    print('\nCAPTION TAIL:\n' + cap + '\n\nSENTENCE:\n' + sen + '\n')
    if info['excluded'] and a.apply:
        sys.exit('refusing to apply: %d tasks are not entirely post-fix' % info['excluded'])
    for p in a.tex:
        patch_tex(p, rows, cap, sen, a.commit, a.apply)
    print('APPLIED' if a.apply else 'preview only (nothing written)')
