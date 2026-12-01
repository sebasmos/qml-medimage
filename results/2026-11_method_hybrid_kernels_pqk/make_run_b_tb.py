#!/usr/bin/env python
"""make_run_b_tb.py -- writes run_b_tb.py (RUNBOOK row D20): run_b.py with a deterministic tie-break among near-equal cross-validated candidates.
Rule: among the candidates whose score is within TB_TOL (0.001) of the maximum, take the first (TB_DIR=first) or the last (TB_DIR=last) in the order the candidates are built.
Every text edit must apply exactly once."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, 'run_b.py'), encoding='utf-8').read()


def sub(old, new):
    global src
    assert src.count(old) == 1, old[:60]
    src = src.replace(old, new)


sub("_G2 = {}\n", '''_G2 = {}
TB_TOL = 1e-3
TB_DIR = os.environ.get('TB_DIR', 'first')


def tb_pick(sc):
    """sc: dict candidate -> score in construction order; the first (or last) candidate within TB_TOL of the best."""
    m = max(sc.values())
    c = [k for k, v in sc.items() if v >= m - TB_TOL]
    return c[0] if TB_DIR == 'first' else c[-1]


_orig_comb = s1.combine


def _comb(kset, rule, ytr, y_pm, folds, cache):
    if rule in ('cka_select', 'cv_select'):
        names = list(kset)
        best = tb_pick({n: cache['cka' if rule == 'cka_select' else 'cv'][n] for n in names})
        w = {n: float(n == best) for n in names}
        return kset[best][0], kset[best][1], {best: 1.0}
    return _orig_comb(kset, rule, ytr, y_pm, folds, cache)


s1.combine = _comb
''')
sub("    b_best = max(cvs, key=cvs.get)\n", "    b_best = tb_pick(cvs)\n")
sub('''    best = None
    for bk, B in BL.items():
        for m in mults:
            a_, b_, g_ = s1.pqk_from_bloch(*B, m)
            sc = cv_auc(a_, ytr, folds)
            if best is None or sc > best[0]:
                best = (sc, bk, m, a_, b_)
''', '''    pscore = {}
    for bk, B in BL.items():
        for m in mults:
            a_, b_, g_ = s1.pqk_from_bloch(*B, m)
            pscore[(bk, m)] = cv_auc(a_, ytr, folds)
    pk = tb_pick(pscore)
    a_, b_, g_ = s1.pqk_from_bloch(*BL[pk[0]], pk[1])
    best = (pscore[pk], pk[0], pk[1], a_, b_)
''')
sub("        bm = max(cvv, key=cvv.get)\n", "        bm = tb_pick(cvv)\n")
sub('''    best = None
    for w in simplex_grid(len(groups)):
        K = sum(wi * g[0] for wi, g in zip(w, groups) if wi > 0)
        sc = float(roc_auc_score(ytr, oof_scores(K, ytr, folds)))
        if best is None or sc > best[0]:
            best = (sc, w)
    return np.array(best[1]), best[0]
''', '''    gs = {}
    for w in simplex_grid(len(groups)):
        K = sum(wi * g[0] for wi, g in zip(w, groups) if wi > 0)
        gs[tuple(w)] = float(roc_auc_score(ytr, oof_scores(K, ytr, folds)))
    wb = tb_pick(gs)
    return np.array(wb), gs[wb]
''')
assert chr(0x2014) not in src
open(os.path.join(HERE, 'run_b_tb.py'), 'w', encoding='utf-8').write(src)
print('written run_b_tb.py')
