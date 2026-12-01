#!/usr/bin/env python
"""
run_t07d.py -- T07d: follow-up of T07c (RUNBOOK.md of this folder, written before any run).

  python run_t07d.py selftest
  python run_t07d.py stageA --model rad-dino --q 8 --seed 0                    # no training: retunes the stored T07c parameters and the untrained control on the wider grid
  python run_t07d.py stageB --model rad-dino --q 8 --seed 0 --kernel both      # continues the stored T07c training from iteration 200 to at most 800 (stop rule), held-out alignment, wider grid
  python run_t07d.py timing --model rad-dino --q 64 --par 3                    # seconds per objective evaluation, serial and with the worker pool

Imports the T07c code (run_t07c.context: same circuit, same subsample, same objective) and through it the T07 and T07b code of
results/2026-11_method_hybrid_kernels_pqk, unchanged. The private store of T07c is read and never written.
Aggregates only in the repository. Parameters, checkpoints and per-row test scores go to T07D_PRIV (outside the repository; PhysioNet DUA).
"""
import argparse
import json
import os
import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
T7C = os.path.join(RES, '2026-11_trained_circuit_t07c')
HK = os.path.join(RES, '2026-11_method_hybrid_kernels_pqk')
ROOT = os.environ.get('T07D_ROOT', HERE)                                        # parts_stageA, parts_stageB
PRIV = os.environ.get('T07D_PRIV', '/orcd/pool/005/sebasmos/qml_t07d_private')   # outside the repository
SRC = os.environ.get('T07D_SRC', '/orcd/pool/005/sebasmos/qml_t07c_private')     # private store of T07c, read only
sys.path.insert(0, T7C)
import run_t07c as C7  # noqa: E402

GAIN = 0.8            # the gain selected in every cell of T07c
ITERS = 800           # upper limit of SPSA iterations (T07c: 200)
MIN_IT = 200          # the stop rule is checked from this iteration on
WIN = 100             # window of the stop rule, in iterations
FRAC = 0.10           # stop when the gain of the last WIN iterations is below FRAC of the total gain
SCALES_N = (1.0, 0.5, 0.25, 0.125)                    # angle scales of T07c (narrow grid), in the order of T07c
SCALES_W = SCALES_N + (0.0625, 0.03125)               # wide grid
MULTS_N = (0.25, 0.5, 1.0, 2.0, 4.0)                  # projected-kernel gamma multipliers of T07c, in the order of T07c
MULTS_W = (0.0625, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
KERNELS = ('pqk', 'fid')
HOLD_SEED = 4500      # generator of the held-out rows: HOLD_SEED + seed
_CTX = None


def _save(path, obj):
    with open(path + '.tmp', 'wb') as f:
        pickle.dump(obj, f)
    os.replace(path + '.tmp', path)


def _load(path):
    with open(path, 'rb') as f:
        return pickle.load(f)


# ----------------------------------------------------------------------------- stop rule and SPSA (same arithmetic as run_t07c.spsa_c)
def best_upto(cands, k):
    return max(c[0] for c in cands if c[2] <= k)


def fired(cands, k, min_it=MIN_IT, win=WIN, frac=FRAC):
    """Stop rule at the candidate iteration k (a multiple of 10): with b(k) the best subsample alignment among the candidates up to k,
    stop if k >= min_it and b(k) - b(k - win) < frac * (b(k) - b(0)). Never fires while b(k) = b(0)."""
    if k < min_it or k < win:
        return False
    b = best_upto(cands, k)
    return (b - best_upto(cands, k - win)) < frac * (b - cands[0][0])


def spsa_d(ev, th0, rng, t, iters, state_path=None, stop=True, min_it=MIN_IT, log=None):
    """SPSA of T07c (run_t07c.spsa_c: calibrated gain, same decay exponents, same generator stream, candidates every 10 iterations), continued from the
    state found at state_path, with the stop rule checked at every candidate iteration. ev(list of parameter vectors) -> list of objective values
    (the two sides of a difference quotient are evaluated in one call so that they can run in two processes). Returns the state."""
    st = _load(state_path) if state_path and os.path.exists(state_path) else None
    if st is None:                                      # fresh start: self-test and smoke test only; production starts from the stored T07c state
        o0 = ev([th0])[0]
        mags = []
        for _ in range(C7.NCAL):
            d = rng.choice([-1.0, 1.0], size=len(th0))
            a, b = ev([th0 + C7.C0 * d, th0 - C7.C0 * d])
            mags.append(abs(a - b) / (2 * C7.C0))
        st = dict(k=0, th=th0.copy(), o0=float(o0), gbar_raw=float(np.mean(mags)), cands=[(float(o0), th0.copy(), 0)], nclip=0, rng=rng.get_state())
        if state_path:
            _save(state_path, st)
    st.setdefault('stop_iter', None)
    rng.set_state(st['rng'])
    th = st['th'].copy()
    gbar = max(st['gbar_raw'], C7.GFLOOR)
    k = st['k']
    t0 = time.time()
    while st['stop_iter'] is None:
        if stop and k % 10 == 0 and fired(st['cands'], k, min_it):
            st['stop_iter'] = k
            if state_path:
                _save(state_path, st)
            break
        if k >= iters:
            break
        tk, ck = t / (k + 1) ** 0.602, C7.C0 / (k + 1) ** 0.101
        d = rng.choice([-1.0, 1.0], size=len(th))
        op, om = ev([th + ck * d, th - ck * d])
        g = (op - om) / (2 * ck)
        r = g / gbar
        if abs(r) > 1.0:
            st['nclip'] += 1
            r = float(np.sign(r))
        th = th + tk * r * d
        k += 1
        if k % 10 == 0:
            st['cands'].append((float(ev([th])[0]), th.copy(), k))
            st.update(k=k, th=th.copy(), rng=rng.get_state())
            if state_path:
                _save(state_path, st)
            if log and k % 50 == 0:
                log(f'  iter {k} alignment {st["cands"][-1][0]:.5f} best {best_upto(st["cands"], k):.5f} | {time.time() - t0:.0f}s')
    return st


def selftest():
    """Toy objective: (1) spsa_d without the stop rule equals run_t07c.spsa_c; (2) a T07c state of 200 iterations continued to 800 equals an uninterrupted run of 800;
    (3) the stop rule fires at the first candidate iteration that meets it, the candidates before it are those of the run without the rule, and a second call does nothing."""
    import tempfile
    q = 6
    tgt = np.linspace(-1, 1, 2 * q)

    def obj(th):
        return float(-1e-3 * np.sum((th - tgt) ** 2))

    def ev(ths):
        return [obj(x) for x in ths]
    th0 = np.concatenate([np.ones(q), np.zeros(q)])
    a = C7.spsa_c(obj, th0, np.random.RandomState(3), GAIN, iters=60)
    s = spsa_d(ev, th0, np.random.RandomState(3), GAIN, 60, stop=False)
    b = max(s['cands'], key=lambda c: c[0])
    assert np.array_equal(a['th'], b[1]) and a['o1'] == b[0] and a['nclip'] == s['nclip'], 'spsa_d differs from spsa_c'
    full = C7.spsa_c(obj, th0, np.random.RandomState(3), GAIN, iters=800)
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, 's.pkl')
        C7.spsa_c(obj, th0, np.random.RandomState(3), GAIN, iters=200, state_path=p)        # the stored T07c state
        st0 = _load(p)
        assert st0['k'] == 200 and len(st0['cands']) == 21
        p2 = os.path.join(td, 'c.pkl')
        _save(p2, st0)
        s2 = spsa_d(ev, th0, np.random.RandomState(99), GAIN, 800, state_path=p2, stop=False)
        b2 = max(s2['cands'], key=lambda c: c[0])
        assert s2['k'] == 800 and len(s2['cands']) == 81 and np.array_equal(full['th'], b2[1]) and full['o1'] == b2[0] and full['nclip'] == s2['nclip'], 'continuation differs from the uninterrupted run'
        p3 = os.path.join(td, 'd.pkl')
        _save(p3, st0)
        s3 = spsa_d(ev, th0, np.random.RandomState(99), GAIN, 800, state_path=p3, stop=True)
        ks = [k for k in range(MIN_IT, 801, 10) if fired(s2['cands'], k)]
        want = ks[0] if ks else None
        assert s3['stop_iter'] == want, (s3['stop_iter'], want)
        n = len(s3['cands'])
        assert all(x[0] == y[0] and np.array_equal(x[1], y[1]) for x, y in zip(s3['cands'], s2['cands'][:n])), 'candidates before the stop differ'
        s4 = spsa_d(ev, th0, np.random.RandomState(5), GAIN, 800, state_path=p3, stop=True)
        assert s4['k'] == s3['k'] and len(s4['cands']) == n, 'a second call changed a stopped run'
    c = [(0.0, None, 0)] + [(0.0, None, k) for k in range(10, 310, 10)]
    assert not fired(c, 200) and not fired(c, 300), 'the rule fired without any gain'
    c = [(0.0, None, 0)] + [(min(k, 100) / 100.0, None, k) for k in range(10, 310, 10)]
    assert fired(c, 200) and not fired(c, 190) and not fired(c[:16], 150), 'stop rule'
    print(f'toy objective: stop rule fired at iteration {s3["stop_iter"]} (limit 800); continuation equals the uninterrupted run')
    print('selftest passed')


# ----------------------------------------------------------------------------- the T07c setting plus the held-out rows
def hold_index(ytr, sub, seed, m=400):
    """m training rows outside the training subsample, stratified as run_r4.sub_index, generator HOLD_SEED + seed."""
    rs = np.random.RandomState(HOLD_SEED + seed)
    rest = np.setdiff1d(np.arange(len(ytr)), sub)
    pos, neg = rest[ytr[rest] == 1], rest[ytr[rest] == 0]
    npos = int(round(m * len(pos) / len(rest)))
    return np.sort(np.concatenate([rs.choice(pos, npos, replace=False), rs.choice(neg, m - npos, replace=False)]))


def make_ctx(model, q, seed):
    ctx = C7.context(model, q, seed)
    R, Ftr, ytr, gram, blo, A_of = (ctx[k] for k in ('R', 'Ftr', 'ytr', 'gram', 'blo', 'A_of'))
    sub = R.sub_index(ytr, seed, 400)
    hold = hold_index(ytr, sub, seed)
    assert len(np.intersect1d(sub, hold)) == 0 and len(hold) == 400
    Yc, nY = R.label_gram(ytr[hold])
    ctx['hold'] = {'fid': lambda th: R.align(gram(A_of(th, Ftr[hold])), Yc, nY),
                   'pqk': lambda th: R.align(R.pqk_gram(blo(A_of(th, Ftr[hold]))), Yc, nY)}
    return ctx


def _init(model, q, seed):
    global _CTX
    warnings.filterwarnings('ignore')
    _CTX = make_ctx(model, q, seed)


def _work(job):
    c, kind = _CTX, job[0]
    if kind == 'obj':
        return c['objs'][job[1]](job[2])
    if kind == 'hold':
        return c['hold'][job[1]](job[2])
    th, s = job[1], job[2]
    if kind == 'ktr':                                   # as tune_fid of T07c: training Gram with unit diagonal
        K = c['gram'](c['A_of'](th, c['Ftr'], s))
        np.fill_diagonal(K, 1.0)
        return K
    if kind == 'kte':
        return c['gram'](c['A_of'](th, c['Fte'], s), c['A_of'](th, c['Ftr'], s))
    if kind == 'blo':
        return c['blo'](c['A_of'](th, c['Ftr'], s)), c['blo'](c['A_of'](th, c['Fte'], s))
    raise ValueError(kind)


class Ex:
    """Runs jobs in this process (par <= 1) or in par worker processes, each of which builds the same context. Same functions, same values."""

    def __init__(self, ctx, par, key):
        global _CTX
        _CTX = ctx
        self.pool = None
        if par > 1:
            import multiprocessing as mp
            self.pool = mp.get_context('spawn').Pool(par, initializer=_init, initargs=key)

    def map(self, jobs):
        if self.pool is None:
            return [_work(j) for j in jobs]
        rs = [self.pool.apply_async(_work, (j,)) for j in jobs]
        return [r.get() for r in rs]

    def close(self):
        if self.pool is not None:
            self.pool.terminate()
            self.pool.join()


def ckdir(model, q, seed):
    d = os.path.join(PRIV, 'ckpt', f'{model}_q{q}_s{seed}')
    os.makedirs(d, exist_ok=True)
    return d


def src_file(model, q, seed, name):
    return os.path.join(SRC, 'ckpt', f'{model}_q{q}_s{seed}', name)


# ----------------------------------------------------------------------------- tuning on the wide grid (and the narrow grid of T07c as a replica)
def tune(ctx, ex, kernel, th, tag, det0, narrow, common):
    """CV-AUC on the training rows for every grid point; the wide pick (method <kernel><tag>w) and, if narrow, the pick restricted to the T07c grid in the T07c order
    (method <kernel><tag>n, a replica of T07c). Returns [(name, row, decision values on the test rows)]. The test Gram is computed for the picks only."""
    import run_b as RB
    import run as s1
    from sklearn.svm import SVC
    R, ytr, yte, folds = (ctx[k] for k in ('R', 'ytr', 'yte', 'folds'))

    def dec_of(K):
        return SVC(kernel='precomputed', C=1.0, class_weight='balanced').fit(K[0], ytr).decision_function(K[1])
    out = []
    if kernel == 'fid':
        Ks = ex.map([('ktr', th, c) for c in SCALES_W])
        cvs = [RB.cv_auc(K, ytr, folds) for K in Ks]

        def pick(n):
            b = 0
            for i in range(1, n):
                if cvs[i] > cvs[b]:
                    b = i
            return b
        picks = {'w': pick(len(SCALES_W))}
        if narrow:
            picks['n'] = pick(len(SCALES_N))
        need = sorted(set(picks.values()))
        Kte = dict(zip(need, ex.map([('kte', th, SCALES_W[i]) for i in need])))
        for g, i in picks.items():
            K = s1.scale_pair(Ks[i], Kte[i])
            det = {'c': SCALES_W[i], 'grid': g, 'cv_grid': {str(c): round(v, 6) for c, v in zip(SCALES_W, cvs)}}
            det.update(det0)
            name = f'{kernel}{tag}{g}'
            out.append((name, R.mkrow(common, name, 'quantum', K, ytr, yte, folds, det, cv=cvs[i]), dec_of(K)))
    else:
        Rs = ex.map([('blo', th, c) for c in SCALES_W])
        cv = {}
        for ci, c in enumerate(SCALES_W):
            for m in MULTS_W:
                cv[(c, m)] = RB.cv_auc(s1.pqk_from_bloch(Rs[ci][0], Rs[ci][1], m)[0], ytr, folds)

        def pick(scales, mults):
            b = None
            for c in scales:
                for m in mults:
                    if b is None or cv[(c, m)] > cv[b]:
                        b = (c, m)
            return b
        picks = {'w': pick(SCALES_W, MULTS_W)}
        if narrow:
            picks['n'] = pick(SCALES_N, MULTS_N)
        for g, (c, m) in picks.items():
            ci = SCALES_W.index(c)
            a_, b_, _ = s1.pqk_from_bloch(Rs[ci][0], Rs[ci][1], m)
            K = s1.scale_pair(a_, b_)
            det = {'c': c, 'mult': m, 'grid': g, 'cv_grid': {f'{cc}|{mm}': round(v, 6) for (cc, mm), v in cv.items()}}
            det.update(det0)
            name = f'{kernel}{tag}{g}'
            out.append((name, R.mkrow(common, name, 'quantum', K, ytr, yte, folds, det, cv=cv[(c, m)]), dec_of(K)))
    return out


class Rows:
    """Rows of one run, written one group at a time to the private store so that a preempted task continues."""

    def __init__(self, d):
        self.d, self.rows, self.scores = d, [], {}

    def path(self, group):
        return os.path.join(self.d, f'rows_{group}.json')

    def reuse(self, group):
        if os.path.exists(self.path(group)):
            for z in json.load(open(self.path(group))):
                self.rows.append(z['row'])
                self.scores[z['row']['method']] = np.array(z['dec'])
            return True
        return False

    def add(self, group, triples):
        with open(self.path(group) + '.tmp', 'w') as f:
            json.dump([dict(row=row, dec=dec.tolist()) for _, row, dec in triples], f)
        os.replace(self.path(group) + '.tmp', self.path(group))
        for name, row, dec in triples:
            self.rows.append(row)
            self.scores[name] = dec


def write_out(a, ctx, rw, stage, suffix=''):
    sd = os.path.join(PRIV, 'scores')
    os.makedirs(sd, exist_ok=True)
    np.savez_compressed(os.path.join(sd, f'{stage}_{a.model}_q{a.q}_s{a.seed}{suffix}.npz'), y=ctx['yte'], subject=ctx['B4'].subjects_of(a.model, a.seed, ctx['yte']),
                        **{'dec_' + k: v for k, v in rw.scores.items()})
    out = os.path.join(ROOT, f'parts_stage{stage}')
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f'res_{a.model}_q{a.q}_insurance_none_n0_d0_s{a.seed}{suffix}.csv')
    pd.DataFrame(rw.rows).to_csv(path + '.tmp', index=False)
    os.replace(path + '.tmp', path)
    return path


# ----------------------------------------------------------------------------- stage A: retune of the stored T07c parameters, no training
def stageA(a):
    path = os.path.join(ROOT, 'parts_stageA', f'res_{a.model}_q{a.q}_insurance_none_n0_d0_s{a.seed}.csv')
    if os.path.exists(path):
        print('already done', path, flush=True)
        return
    t0 = time.time()
    ctx = make_ctx(a.model, a.q, a.seed)
    ex = Ex(ctx, a.par, (a.model, a.q, a.seed))
    common = ctx['R'].common_of(a.model, a.q, a.seed, ctx['ytr'], ctx['yte'])
    rw = Rows(ckdir(a.model, a.q, a.seed))
    for kernel in KERNELS:
        fin = _load(src_file(a.model, a.q, a.seed, f'final_{kernel}_g{GAIN}.pkl'))
        assert fin['iters'] == 200 and fin['gain'] == GAIN and fin['kernel'] == kernel
        for tag, th, det0 in (('T200', fin['th'], {k: fin[k] for k in C7.MOVE_KEYS}), ('U', ctx['th0'], {})):
            group = f'A_{kernel}{tag}'
            if not rw.reuse(group):
                rw.add(group, tune(ctx, ex, kernel, th, tag, det0, True, common))
            print(f'{a.model} q={a.q} seed={a.seed} stage A {kernel}{tag} done | {time.time() - t0:.0f}s', flush=True)
    ex.close()
    write_out(a, ctx, rw, 'A')
    print(f'{a.model} q={a.q} seed={a.seed} t07d A ' + ' '.join(f"{r['method']}={r['auc']:.4f}" for r in rw.rows) + f' | {time.time() - t0:.0f}s', flush=True)


# ----------------------------------------------------------------------------- stage B: longer training with a stop rule
B_KEYS = ('gain', 'iters_limit', 'iters_run', 'stop_iter', 'fired', 'norm', 'norm_s', 'norm_b', 'max_abs', 'kta_start', 'kta_end', 'kept_iter', 'kta_kept200', 'kept_iter200', 'kta_last',
          'hold_start', 'hold_kept', 'hold_kept200', 'hold_last', 'gbar', 'nclip', 'last_norm', 'resume_absdiff')


def train_b(ctx, ex, a, kernel, log):
    d = ckdir(a.model, a.q, a.seed)
    fin = os.path.join(d, f'final_{kernel}.pkl')
    if os.path.exists(fin):
        return _load(fin)
    sp = os.path.join(d, f'state_{kernel}.pkl')
    chk = os.path.join(d, f'check_{kernel}.json')
    if not os.path.exists(sp):
        if a.fresh:                                     # smoke test only
            pass
        else:
            st0 = _load(src_file(a.model, a.q, a.seed, f'state_{kernel}_g{GAIN}.pkl'))
            assert st0['k'] == 200 and len(st0['cands']) == 21, 'the stored T07c state is not at iteration 200'
            # guard (amendment 3): the objective recomputed at the stored iteration-200 parameters must be the stored value, else the context is not that of T07c
            diff = abs(ex.map([('obj', kernel, st0['th'])])[0] - st0['cands'][-1][0])
            assert diff < 1e-5, f'the objective at the stored iteration-200 parameters differs from the stored value by {diff:.2e}'
            with open(chk, 'w') as f:
                json.dump({'resume_absdiff': float(diff)}, f)
            _save(sp, st0)                              # a copy; the T07c store is not written
    resume = json.load(open(chk))['resume_absdiff'] if os.path.exists(chk) else -1.0
    t0 = time.time()
    th0 = ctx['th0']
    st = spsa_d(lambda ths: ex.map([('obj', kernel, x) for x in ths]), th0, np.random.RandomState(C7.SEED_OFFSET[kernel] + a.seed), GAIN, a.iters, state_path=sp, log=log)
    hp = os.path.join(d, f'hold_{kernel}.pkl')
    H = _load(hp) if os.path.exists(hp) else {}
    miss = [c for c in st['cands'] if c[2] not in H]
    for i in range(0, len(miss), 12):
        vals = ex.map([('hold', kernel, c[1]) for c in miss[i:i + 12]])
        H.update({c[2]: float(v) for c, v in zip(miss[i:i + 12], vals)})
        _save(hp, H)
    best = max(st['cands'], key=lambda c: c[0])         # the earliest candidate wins a tie, as T07c
    c200 = [c for c in st['cands'] if c[2] <= 200]
    b200 = max(c200, key=lambda c: c[0])
    dl = best[1] - th0
    q = a.q
    r = dict(th=best[1], kernel=kernel, gain=GAIN, iters_limit=a.iters, iters_run=int(st['k']), stop_iter=st['stop_iter'], fired=bool(st['stop_iter'] is not None),
             norm=float(np.linalg.norm(dl)), norm_s=float(np.linalg.norm(dl[:q])), norm_b=float(np.linalg.norm(dl[q:])), max_abs=float(np.abs(dl).max()),
             kta_start=float(st['o0']), kta_end=float(best[0]), kept_iter=int(best[2]), kta_kept200=float(b200[0]), kept_iter200=int(b200[2]), kta_last=float(st['cands'][-1][0]),
             hold_start=H[0], hold_kept=H[int(best[2])], hold_kept200=H[int(b200[2])], hold_last=H[int(st['cands'][-1][2])],
             gbar=float(st['gbar_raw']), nclip=int(st['nclip']), resume_absdiff=resume, last_norm=float(np.linalg.norm(st['cands'][-1][1] - th0)), seconds_last_call=round(time.time() - t0, 1),
             curve=[(int(c[2]), float(c[0]), H[c[2]]) for c in st['cands']])
    _save(fin, r)
    return r


def stageB(a):
    kernels = KERNELS if a.kernel == 'both' else (a.kernel,)
    ctx = ex = None
    for kernel in kernels:
        suffix = f'_{kernel}'
        path = os.path.join(ROOT, 'parts_stageB', f'res_{a.model}_q{a.q}_insurance_none_n0_d0_s{a.seed}{suffix}.csv')
        if os.path.exists(path):
            print('already done', path, flush=True)
            continue
        t0 = time.time()
        if ctx is None:
            ctx = make_ctx(a.model, a.q, a.seed)
            ex = Ex(ctx, a.par, (a.model, a.q, a.seed))
        common = ctx['R'].common_of(a.model, a.q, a.seed, ctx['ytr'], ctx['yte'])
        r = train_b(ctx, ex, a, kernel, lambda s: print(f'{a.model} q={a.q} seed={a.seed} {kernel}' + s, flush=True))
        print(f"{a.model} q={a.q} seed={a.seed} {kernel} trained: iterations {r['iters_run']} stop {r['stop_iter']} kept {r['kept_iter']} alignment {r['kta_start']:.4f} -> {r['kta_end']:.4f} "
              f"held-out {r['hold_start']:.4f} -> {r['hold_kept']:.4f} norm {r['norm']:.3f} | {time.time() - t0:.0f}s", flush=True)
        rw = Rows(ckdir(a.model, a.q, a.seed))
        group = f'B_{kernel}T800'
        if not rw.reuse(group):
            rw.add(group, tune(ctx, ex, kernel, r['th'], 'T800', {k: r[k] for k in B_KEYS}, False, common))
        out = os.path.join(ROOT, 'parts_stageB')
        os.makedirs(out, exist_ok=True)
        cp = os.path.join(out, f'curve_{a.model}_q{a.q}_s{a.seed}_{kernel}.csv')
        pd.DataFrame([dict(model=a.model, q=a.q, seed=a.seed, kernel=kernel, k=k, kta_sub=s, kta_hold=h) for k, s, h in r['curve']]).to_csv(cp + '.tmp', index=False)
        os.replace(cp + '.tmp', cp)
        write_out(a, ctx, rw, 'B', suffix)
        print(f'{a.model} q={a.q} seed={a.seed} t07d B ' + ' '.join(f"{x['method']}={x['auc']:.4f}" for x in rw.rows) + f' | {time.time() - t0:.0f}s', flush=True)
    if ex is not None:
        ex.close()


def timing(a):
    ctx = make_ctx(a.model, a.q, 0)
    th0 = ctx['th0']
    rs = np.random.RandomState(0)
    ths = [th0 + 0.1 * rs.choice([-1.0, 1.0], size=len(th0)) for _ in range(2)]
    for kernel in KERNELS:
        t0 = time.time()
        v = [ctx['objs'][kernel](x) for x in ths]
        ts = time.time() - t0
        print(f'timing {a.model} q={a.q} {kernel}: serial {ts / 2:.2f} s per objective evaluation', flush=True)
        if a.par > 1:
            ex = Ex(ctx, a.par, (a.model, a.q, 0))
            ex.map([('obj', kernel, th0)] * a.par)          # the workers build their context
            t0 = time.time()
            w = ex.map([('obj', kernel, x) for x in ths])
            tp = time.time() - t0
            hv = ex.map([('hold', kernel, th0)])[0]
            ex.close()
            assert w == v, 'the worker pool gives other objective values than this process'
            assert hv == ctx['hold'][kernel](th0)
            print(f'timing {a.model} q={a.q} {kernel}: pool of {a.par}: {tp:.2f} s per pair of evaluations, values identical to the serial ones', flush=True)


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['selftest', 'stageA', 'stageB', 'timing'])
    ap.add_argument('--model', default='rad-dino')
    ap.add_argument('--q', type=int, default=8)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--kernel', default='both', choices=['both', 'fid', 'pqk'])
    ap.add_argument('--par', type=int, default=0, help='worker processes (0 or 1: none); values are identical either way')
    ap.add_argument('--iters', type=int, default=ITERS, help='smoke test only; production uses the default')
    ap.add_argument('--fresh', action='store_true', help='smoke test only: train from the start when no stored T07c state exists')
    a = ap.parse_args()
    if not os.environ.get('T07D_SMOKE'):
        assert a.iters == ITERS and not a.fresh, 'production runs use the pre-registered limit and the stored T07c states'
    {'selftest': lambda _: selftest(), 'stageA': stageA, 'stageB': stageB, 'timing': timing}[a.cmd](a)
    print('done', flush=True)
    sys.stdout.flush()
    os._exit(0)      # as run_t07c: skip interpreter teardown
