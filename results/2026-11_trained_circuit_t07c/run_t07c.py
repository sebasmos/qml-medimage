#!/usr/bin/env python
"""
run_t07c.py -- T07c: the trainable circuit of T07 and T07b with a training schedule strong enough to move (RUNBOOK.md of this folder, written before any run).

  python run_t07c.py selftest
  python run_t07c.py stage1 --model rad-dino --q 8 --seed 0 --gain 0.2      # training only: subsample alignment, no test data touched
  python run_t07c.py stage2 --model rad-dino --q 8 --seed 0                 # reads selection.json; trains (or reuses) at the selected gain, then tunes and scores
  python run_t07c.py timing --model rad-dino --q 64                         # seconds per objective evaluation

Imports the T07 and T07b code of results/2026-11_method_hybrid_kernels_pqk unchanged (same circuit, same subsample, same objective, same tuning).
Aggregates only in the repository. Trained parameters, checkpoints and per-row test scores go to T07C_PRIV (outside the repository; PhysioNet DUA).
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
HK = os.path.join(os.path.dirname(HERE), '2026-11_method_hybrid_kernels_pqk')
ROOT = os.environ.get('T07C_ROOT', HERE)                                      # parts_stage1, parts_stage2, selection.json
PRIV = os.environ.get('T07C_PRIV', '/orcd/pool/005/sebasmos/qml_t07c_private')  # outside the repository

ITERS = 200          # SPSA iterations (T07 and T07b: 60)
NCAL = 5             # calibration draws at the start point
C0 = 0.1             # perturbation size at k = 0 (as T07)
GFLOOR = 1e-12       # floor of the calibrated gradient magnitude
GAINS = (0.05, 0.2, 0.8)
KERNELS = ('pqk', 'fid')
SEED_OFFSET = {'fid': 6100, 'pqk': 6200}   # as T07 and T07b


def _save(path, obj):
    with open(path + '.tmp', 'wb') as f:
        pickle.dump(obj, f)
    os.replace(path + '.tmp', path)


def spsa_c(obj, th0, rng, t, iters=ITERS, state_path=None):
    """SPSA of T07 (same decay exponents, Rademacher perturbations, candidates every 10 iterations, best subsample objective kept) with a calibrated gain:
    gbar = mean absolute two-sided difference quotient over NCAL perturbations at the start; step_k = t / (k+1)^0.602 * clip(ghat_k / gbar, -1, 1) * delta_k,
    so the first step moves every parameter by about t and no step moves a parameter by more than t / (k+1)^0.602.
    Resumable: the state (iterate, candidates, generator state) is written every 10 iterations. Returns a dict."""
    st = None
    if state_path and os.path.exists(state_path):
        with open(state_path, 'rb') as f:
            st = pickle.load(f)
    if st is None:
        o0 = obj(th0)
        mags = []
        for _ in range(NCAL):
            d = rng.choice([-1.0, 1.0], size=len(th0))
            mags.append(abs(obj(th0 + C0 * d) - obj(th0 - C0 * d)) / (2 * C0))
        st = dict(k=0, th=th0.copy(), o0=float(o0), gbar_raw=float(np.mean(mags)), cands=[(float(o0), th0.copy(), 0)], nclip=0, rng=rng.get_state())
        if state_path:
            _save(state_path, st)
    rng.set_state(st['rng'])
    th = st['th'].copy()
    gbar = max(st['gbar_raw'], GFLOOR)
    for k in range(st['k'], iters):
        tk, ck = t / (k + 1) ** 0.602, C0 / (k + 1) ** 0.101
        d = rng.choice([-1.0, 1.0], size=len(th))
        g = (obj(th + ck * d) - obj(th - ck * d)) / (2 * ck)
        r = g / gbar
        if abs(r) > 1.0:
            st['nclip'] += 1
            r = float(np.sign(r))
        th = th + tk * r * d
        if (k + 1) % 10 == 0:
            st['cands'].append((float(obj(th)), th.copy(), k + 1))
            st.update(k=k + 1, th=th.copy(), rng=rng.get_state())
            if state_path:
                _save(state_path, st)
    best = max(st['cands'], key=lambda c: c[0])      # the earliest candidate wins a tie
    return dict(th=best[1], o0=st['o0'], o1=float(best[0]), kept_iter=int(best[2]), gbar=st['gbar_raw'], nclip=int(st['nclip']), last_obj=float(st['cands'][-1][0]),
                last_norm=float(np.linalg.norm(st['cands'][-1][1] - th0)))


def selftest():
    """Checks of the schedule on a toy objective: determinism, resume equals an uninterrupted run, the step bound, and that the calibrated schedule climbs where the T07 schedule barely moves."""
    import tempfile
    q = 6
    tgt = np.linspace(-1, 1, 2 * q)

    def obj(th):
        return float(-1e-3 * np.sum((th - tgt) ** 2))      # small gradients, as the alignment
    th0 = np.concatenate([np.ones(q), np.zeros(q)])
    a = spsa_c(obj, th0, np.random.RandomState(1), 0.2, iters=60)
    b = spsa_c(obj, th0, np.random.RandomState(1), 0.2, iters=60)
    assert np.array_equal(a['th'], b['th']), 'not deterministic'
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, 's.pkl')
        spsa_c(obj, th0, np.random.RandomState(1), 0.2, iters=30, state_path=p)
        c = spsa_c(obj, th0, np.random.RandomState(99), 0.2, iters=60, state_path=p)     # the generator comes from the state, not from the argument
    assert np.array_equal(a['th'], c['th']) and a['o1'] == c['o1'], 'resume differs from the uninterrupted run'
    bound = 0.2 * sum(1.0 / (k + 1) ** 0.602 for k in range(60))
    assert np.abs(a['th'] - th0).max() <= bound + 1e-12
    assert a['o1'] > a['o0'] and np.linalg.norm(a['th'] - th0) > 0.5, (a['o0'], a['o1'])
    sys.path.insert(0, HK)
    import run_r4b as B4
    t7, o0, o1 = B4.spsa2(obj, th0, np.random.RandomState(1))
    print(f"toy objective: T07 schedule norm {np.linalg.norm(t7 - th0):.4f} gain {o1 - o0:.2e}; calibrated schedule (t = 0.2) norm {np.linalg.norm(a['th'] - th0):.3f} gain {a['o1'] - a['o0']:.2e}")
    print('selftest passed')


# ----------------------------------------------------------------------------- the T07 setting (imported unchanged)
def context(model, q, seed):
    sys.path.insert(0, HK)
    import run_r4 as R
    import run_r4b as B4
    Ftr, Fte, ytr, yte, folds = R.prep(model, seed, q)
    gram, blo = B4.sim_tools_sym(q)
    sub = R.sub_index(ytr, seed, 400)
    Yc, nY = R.label_gram(ytr[sub])

    def A_of(th, F, c=1.0):
        return c * (F * th[:q] + th[q:])
    objs = {'fid': lambda th: R.align(gram(A_of(th, Ftr[sub])), Yc, nY),
            'pqk': lambda th: R.align(R.pqk_gram(blo(A_of(th, Ftr[sub]))), Yc, nY)}
    return dict(R=R, B4=B4, Ftr=Ftr, Fte=Fte, ytr=ytr, yte=yte, folds=folds, gram=gram, blo=blo, A_of=A_of, objs=objs, th0=np.concatenate([np.ones(q), np.zeros(q)]))


def ckdir(model, q, seed):
    d = os.path.join(PRIV, 'ckpt', f'{model}_q{q}_s{seed}')
    os.makedirs(d, exist_ok=True)
    return d


def train(ctx, model, q, seed, kernel, gain):
    """Trained parameters of one kernel type at one gain; reused from the private store if present (so stage 2 reuses stage 1)."""
    d = ckdir(model, q, seed)
    fin = os.path.join(d, f'final_{kernel}_g{gain}.pkl')
    if os.path.exists(fin):
        with open(fin, 'rb') as f:
            return pickle.load(f)
    t0 = time.time()
    th0 = ctx['th0']
    r = spsa_c(ctx['objs'][kernel], th0, np.random.RandomState(SEED_OFFSET[kernel] + seed), gain, state_path=os.path.join(d, f'state_{kernel}_g{gain}.pkl'))
    dl = r['th'] - th0
    r.update(kernel=kernel, gain=gain, iters=ITERS, norm=float(np.linalg.norm(dl)), norm_s=float(np.linalg.norm(dl[:q])), norm_b=float(np.linalg.norm(dl[q:])), max_abs=float(np.abs(dl).max()),
             kta_start=r['o0'], kta_end=r['o1'], seconds=round(time.time() - t0, 1))
    _save(fin, r)
    return r


MOVE_KEYS = ('gain', 'iters', 'norm', 'norm_s', 'norm_b', 'max_abs', 'kta_start', 'kta_end', 'kept_iter', 'gbar', 'nclip', 'last_obj', 'last_norm')


def stage1(a):
    out = os.path.join(ROOT, 'parts_stage1')
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f's1_{a.model}_q{a.q}_s{a.seed}_g{a.gain}.csv')
    if os.path.exists(path):
        print('already done', path, flush=True)
        return
    ctx = context(a.model, a.q, a.seed)
    rows = []
    for kernel in KERNELS:
        r = train(ctx, a.model, a.q, a.seed, kernel, a.gain)
        rows.append(dict(model=a.model, q=a.q, seed=a.seed, kernel=kernel, **{k: r[k] for k in MOVE_KEYS}, seconds=r['seconds']))
        print(f"{a.model} q={a.q} seed={a.seed} {kernel} gain={a.gain} norm={r['norm']:.3f} kta {r['kta_start']:.4f} -> {r['kta_end']:.4f} kept={r['kept_iter']} | {r['seconds']:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(path + '.tmp', index=False)
    os.replace(path + '.tmp', path)


def stage2(a):
    sel_path = os.path.join(ROOT, 'selection.json')
    if not os.path.exists(sel_path):
        print('no selection.json: stage 1 is not decided, nothing run', flush=True)
        return
    sel = json.load(open(sel_path))['cells']
    todo = [k for k in KERNELS if sel.get(f'{k}_q{a.q}', {}).get('status') == 'passed']
    if not todo:
        print(f'q={a.q}: no kernel type passed the stage-1 movement threshold, nothing run (RUNBOOK)', flush=True)
        return
    out = os.path.join(ROOT, 'parts_stage2')
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f'res_{a.model}_q{a.q}_insurance_none_n0_d0_s{a.seed}.csv')
    if os.path.exists(path):
        print('already done', path, flush=True)
        return
    t0 = time.time()
    model, q, seed = a.model, a.q, a.seed
    ctx = context(model, q, seed)
    R, B4 = ctx['R'], ctx['B4']
    import run_b as RB
    import run as s1
    from sklearn.svm import SVC
    Ftr, Fte, ytr, yte, folds, gram, blo, A_of, th0 = (ctx[k] for k in ('Ftr', 'Fte', 'ytr', 'yte', 'folds', 'gram', 'blo', 'A_of', 'th0'))
    common = R.common_of(model, q, seed, ytr, yte)
    ck = ckdir(model, q, seed)
    rows, scores = [], {}

    def done(name):
        return os.path.join(ck, f'row_{name}.json')

    def finish(name, row, dec):
        rows.append(row); scores[name] = dec
        with open(done(name) + '.tmp', 'w') as f:
            json.dump(dict(row=row, dec=dec.tolist()), f)
        os.replace(done(name) + '.tmp', done(name))

    def reuse(name):
        if os.path.exists(done(name)):
            z = json.load(open(done(name)))
            rows.append(z['row']); scores[name] = np.array(z['dec'])
            return True
        return False

    def dec_of(K):
        return SVC(kernel='precomputed', C=1.0, class_weight='balanced').fit(K[0], ytr).decision_function(K[1])

    # the two tuning routines below are those of run_r4b.t07b_seed (same grids, same CV-AUC rule)
    def tune_fid(th, name, mv):
        if reuse(name):
            return
        best = None
        for c in (1.0, 0.5, 0.25, 0.125):
            Ktr = gram(A_of(th, Ftr, c))
            Kte = gram(A_of(th, Fte, c), A_of(th, Ftr, c))
            np.fill_diagonal(Ktr, 1.0)
            sc = RB.cv_auc(Ktr, ytr, folds)
            if best is None or sc > best[0]:
                best = (sc, c, Ktr, Kte)
        K = s1.scale_pair(best[2], best[3])
        det = {'c': best[1]}
        if mv:
            det.update({k: mv[k] for k in MOVE_KEYS})
        finish(name, R.mkrow(common, name, 'quantum', K, ytr, yte, folds, det, cv=best[0]), dec_of(K))

    def tune_pqk(th, name, mv):
        if reuse(name):
            return
        best = None
        for c in (1.0, 0.5, 0.25, 0.125):
            Rtr, Rte = blo(A_of(th, Ftr, c)), blo(A_of(th, Fte, c))
            for m in s1.PQK_MULTS:
                a_, b_, _ = s1.pqk_from_bloch(Rtr, Rte, m)
                sc = RB.cv_auc(a_, ytr, folds)
                if best is None or sc > best[0]:
                    best = (sc, c, m, a_, b_)
        K = s1.scale_pair(best[3], best[4])
        det = {'c': best[1], 'mult': best[2]}
        if mv:
            det.update({k: mv[k] for k in MOVE_KEYS})
        finish(name, R.mkrow(common, name, 'quantum', K, ytr, yte, folds, det, cv=best[0]), dec_of(K))
    tune = {'pqk': tune_pqk, 'fid': tune_fid}
    for kernel in todo:
        mv = train(ctx, model, q, seed, kernel, sel[f'{kernel}_q{q}']['gain'])
        tune[kernel](mv['th'], kernel + 'T', mv)
        tune[kernel](th0, kernel + 'U', None)
    sd = os.path.join(PRIV, 'scores')
    os.makedirs(sd, exist_ok=True)
    np.savez_compressed(os.path.join(sd, f'{model}_q{q}_s{seed}.npz'), y=yte, subject=B4.subjects_of(model, seed, yte), **{'dec_' + k: v for k, v in scores.items()})
    pd.DataFrame(rows).to_csv(path + '.tmp', index=False)
    os.replace(path + '.tmp', path)
    print(f'{model} q={q} seed={seed} t07c ' + ' '.join(f"{r['method']}={r['auc']:.4f}" for r in rows) + f' | {time.time() - t0:.0f}s', flush=True)


def timing(a):
    ctx = context(a.model, a.q, 0)
    for kernel in KERNELS:
        ts = []
        for _ in range(3):
            t0 = time.time(); v = ctx['objs'][kernel](ctx['th0']); ts.append(time.time() - t0)
        print(f'timing {a.model} q={a.q} {kernel}: {np.median(ts):.2f} s per objective evaluation (3 calls: {", ".join(f"{x:.2f}" for x in ts)}), finite={bool(np.isfinite(v))}', flush=True)


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['selftest', 'stage1', 'stage2', 'timing'])
    ap.add_argument('--model', default='rad-dino')
    ap.add_argument('--q', type=int, default=8)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--gain', type=float, default=0.2)
    a = ap.parse_args()
    if a.cmd != 'selftest':
        assert a.gain in GAINS, 'gain outside the pre-registered sweep'
    {'selftest': lambda _: selftest(), 'stage1': stage1, 'stage2': stage2, 'timing': timing}[a.cmd](a)
    print('done', flush=True)
    sys.stdout.flush()
    os._exit(0)      # as run_r4b: skip interpreter teardown of the matrix product state worker pool
