#!/usr/bin/env python
"""
t07d_to_run.py -- Train-only (TO) refit wrapper for results/2026-11_trained_circuit_t07d_train_only (GAP-4b, post hoc).

Imports results/2026-11_trained_circuit_t07d/run_t07d.py unchanged and changes ONLY the MinMax fit line:
qml_exact.data.data_prepare_cv is wrapped to pass fix_leakage=True (unclipped test angles), in BOTH
the main process and every spawned multiprocessing worker (_to_worker_init).

Per RUNBOOK.md Amendment 2, command `init_fid64` initializes the 16 missing fid_q64 iteration-200
checkpoints (seeds 2..9, gain 0.8) strictly inside T07D_PRIV/fid_q64_init/ using unchanged
run_t07c.train under the same 1-line unclipped TO patch, never writing to T07D_SRC (work/t07c_to_private/).

  python t07d_to_run.py selftest
  python t07d_to_run.py init_fid64 --model rad-dino --seed 2
  python t07d_to_run.py stageA --model rad-dino --q 8 --seed 0 --par 0
  python t07d_to_run.py stageB --model rad-dino --q 8 --seed 0 --kernel both --par 0
  python t07d_to_run.py timing --model rad-dino --q 64 --par 3
"""
import argparse
import json
import multiprocessing as mp
import os
import socket
import sys
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
REPO = os.path.dirname(RES)
T7D = os.path.join(RES, '2026-11_trained_circuit_t07d')
T7C = os.path.join(RES, '2026-11_trained_circuit_t07c')
T7C_TO = os.path.join(RES, '2026-11_trained_circuit_t07c_train_only')
HK = os.path.join(RES, '2026-11_method_hybrid_kernels_pqk')

os.environ.setdefault('T07D_ROOT', HERE)
os.environ.setdefault('T07D_PRIV', os.path.join(REPO, 'work', 't07d_to_private'))
os.environ.setdefault('T07D_SRC', os.path.join(REPO, 'work', 't07c_to_private'))
os.environ.setdefault('T07D_SEL', os.path.join(T7C_TO, 'selection.json'))

for p in (REPO, HK, T7C, T7D, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import run as s1  # noqa: E402
import run_b as RB  # noqa: E402
import run_r4 as R  # noqa: E402
import run_r4b as B4  # noqa: E402
from qml_exact import data  # noqa: E402
import run_t07c as C7  # noqa: E402
import run_t07d as D7  # noqa: E402

_ORIG_DATA_PREPARE_CV = data.data_prepare_cv
_TO_CALL_LOG = []
_ACTIVE_EXPORT_ROOT = ''


def _to_data_prepare_cv(n_dim, tr, te, fix_leakage=False, pi_angles=False):
    Ftr, Fte = _ORIG_DATA_PREPARE_CV(n_dim, tr, te, fix_leakage=True, pi_angles=pi_angles)
    _TO_CALL_LOG.append({
        'q': int(n_dim),
        'max_abs_Ftr': float(np.max(np.abs(Ftr))),
        'max_abs_Fte': float(np.max(np.abs(Fte))),
        'n_te_outside_unit': int(np.sum(np.abs(Fte) > 1.0 + 1e-12)),
    })
    return Ftr, Fte


def install_to_patch():
    data.data_prepare_cv = _to_data_prepare_cv


def assert_export_root(export_root):
    want = os.path.realpath(export_root)
    for name in ('qml_exact.data', 'qml_exact.kernels', 'run', 'run_b', 'run_r4', 'run_r4b', 'run_t07c', 'run_t07d'):
        mod = sys.modules.get(name)
        assert mod is not None, f'Module {name} not loaded'
        path = os.path.realpath(getattr(mod, '__file__', ''))
        assert path.startswith(want + os.sep) or path == want, f'Module {name} loaded outside export: {path} vs {want}'
    qve_path = os.path.realpath(_ORIG_DATA_PREPARE_CV.__code__.co_filename)
    assert qve_path.startswith(want + os.sep), f'qve/process.py loaded outside export: {qve_path} vs {want}'
    this_path = os.path.realpath(__file__)
    assert this_path.startswith(want + os.sep), f't07d_to_run loaded outside export: {this_path} vs {want}'


def _to_worker_init(model, q, seed, export_root):
    """Top-level initializer for spawned worker processes: enforces TO patch + export root check."""
    warnings.filterwarnings('ignore')
    install_to_patch()
    if export_root:
        assert_export_root(export_root)
    assert data.data_prepare_cv is _to_data_prepare_cv, 'TO patch missing in spawned worker'
    _TO_CALL_LOG.clear()
    D7._init(model, q, seed)
    assert len(_TO_CALL_LOG) >= 1, 'Spawned worker did not call TO data_prepare_cv'


class _ToEx(D7.Ex):
    """Drop-in replacement for run_t07d.Ex that enforces TO scaling in spawned worker pools."""

    def __init__(self, ctx, par, key):
        D7._CTX = ctx
        self.pool = None
        if par > 1:
            self.pool = mp.get_context('spawn').Pool(
                par,
                initializer=_to_worker_init,
                initargs=(key[0], key[1], key[2], _ACTIVE_EXPORT_ROOT),
            )


_ORIG_SRC_FILE = D7.src_file


def _to_src_file(model, q, seed, name):
    """Read T07c checkpoint from T07D_SRC read-only; fall back to T07D_PRIV/fid_q64_init for fid_q64 seeds 2..9 (Amendment 2)."""
    p = _ORIG_SRC_FILE(model, q, seed, name)
    if os.path.exists(p):
        return p
    alt = os.path.join(D7.PRIV, 'fid_q64_init', 'ckpt', f'{model}_q{q}_s{seed}', name)
    if os.path.exists(alt):
        return alt
    return p


install_to_patch()
D7.Ex = _ToEx
D7.src_file = _to_src_file


def resolve_gain(q, kernel):
    sel_path = os.environ.get('T07D_SEL', '')
    if sel_path and os.path.exists(sel_path):
        cells = json.load(open(sel_path))['cells']
        c = cells.get(f'{kernel}_q{q}', {})
        if 'gain' in c:
            return float(c['gain'])
    return 0.8


def annotate_node(csv_path):
    if not os.path.exists(csv_path):
        return
    df = pd.read_csv(csv_path)
    if 'slurm_node' not in df.columns:
        df['slurm_node'] = socket.gethostname()
        df.to_csv(csv_path + '.tmp', index=False)
        os.replace(csv_path + '.tmp', csv_path)


def run_selftest():
    D7.selftest()
    rng = np.random.RandomState(0)
    Xs_tr = rng.randn(80, 12)
    Xs_te = rng.randn(20, 12)
    Xs_te[0] = 10.0
    Fs_tr_to, Fs_te_to = data.prepare_features(4, Xs_tr, Xs_te)
    Fs_tr_ref, Fs_te_ref = _ORIG_DATA_PREPARE_CV(4, Xs_tr, Xs_te, fix_leakage=True, pi_angles=False)
    Fs_tr_t, _ = _ORIG_DATA_PREPARE_CV(4, Xs_tr, Xs_te, fix_leakage=False, pi_angles=False)
    assert np.array_equal(Fs_tr_to, Fs_tr_ref) and np.array_equal(Fs_te_to, Fs_te_ref)
    assert not np.array_equal(Fs_tr_to, Fs_tr_t)
    assert float(np.max(np.abs(Fs_te_to))) > 1.0 + 1e-6
    print('to_selftest passed', flush=True)


def run_init_fid64(a):
    """Amendment 2: initialize fid_q64 iteration-200 checkpoint strictly inside T07D_PRIV/fid_q64_init/."""
    assert a.q == 64 and a.seed in range(2, 10), f'init_fid64 expects q=64 and seed in 2..9, got q={a.q} s={a.seed}'
    gain = resolve_gain(64, 'fid')
    init_priv = os.path.join(D7.PRIV, 'fid_q64_init')
    os.makedirs(init_priv, exist_ok=True)
    C7.PRIV = init_priv
    fin = os.path.join(init_priv, 'ckpt', f'{a.model}_q64_s{a.seed}', f'final_fid_g{gain}.pkl')
    if os.path.exists(fin):
        print('already initialized', fin, flush=True)
        return
    ctx = C7.context(a.model, 64, a.seed)
    r = C7.train(ctx, a.model, 64, a.seed, 'fid', gain)
    print(
        f"init_fid64 {a.model} q=64 seed={a.seed} gain={gain} norm={r['norm']:.3f} "
        f"kta {r['kta_start']:.4f} -> {r['kta_end']:.4f} kept={r['kept_iter']} | {r['seconds']:.0f}s",
        flush=True,
    )


def run_stageA(a):
    gains = {k: resolve_gain(a.q, k) for k in D7.KERNELS}
    if len(set(gains.values())) == 1:
        D7.GAIN = next(iter(gains.values()))
        D7.stageA(a)
    else:
        path = os.path.join(D7.ROOT, 'parts_stageA', f'res_{a.model}_q{a.q}_insurance_none_n0_d0_s{a.seed}.csv')
        if not os.path.exists(path):
            ctx = D7.make_ctx(a.model, a.q, a.seed)
            ex = D7.Ex(ctx, a.par, (a.model, a.q, a.seed))
            common = ctx['R'].common_of(a.model, a.q, a.seed, ctx['ytr'], ctx['yte'])
            rw = D7.Rows(D7.ckdir(a.model, a.q, a.seed))
            for kernel in D7.KERNELS:
                g = gains[kernel]
                fin = D7._load(D7.src_file(a.model, a.q, a.seed, f'final_{kernel}_g{g}.pkl'))
                assert fin['iters'] == 200 and fin['gain'] == g and fin['kernel'] == kernel
                for tag, th, det0 in (('T200', fin['th'], {k: fin[k] for k in C7.MOVE_KEYS}), ('U', ctx['th0'], {})):
                    group = f'A_{kernel}{tag}'
                    if not rw.reuse(group):
                        rw.add(group, D7.tune(ctx, ex, kernel, th, tag, det0, True, common))
            ex.close()
            D7.write_out(a, ctx, rw, 'A')
    out_csv = os.path.join(D7.ROOT, 'parts_stageA', f'res_{a.model}_q{a.q}_insurance_none_n0_d0_s{a.seed}.csv')
    annotate_node(out_csv)


def run_stageB(a):
    kernels = D7.KERNELS if a.kernel == 'both' else (a.kernel,)
    for k in kernels:
        D7.GAIN = resolve_gain(a.q, k)
        sub_a = argparse.Namespace(**vars(a))
        sub_a.kernel = k
        D7.stageB(sub_a)
        out_csv = os.path.join(D7.ROOT, 'parts_stageB', f'res_{a.model}_q{a.q}_insurance_none_n0_d0_s{a.seed}_{k}.csv')
        annotate_node(out_csv)


def main():
    global _ACTIVE_EXPORT_ROOT
    warnings.filterwarnings('ignore')
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['selftest', 'init_fid64', 'stageA', 'stageB', 'timing'])
    ap.add_argument('--model', default='rad-dino')
    ap.add_argument('--q', type=int, default=8)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--kernel', default='both', choices=['both', 'fid', 'pqk'])
    ap.add_argument('--par', type=int, default=0)
    ap.add_argument('--iters', type=int, default=D7.ITERS)
    ap.add_argument('--fresh', action='store_true')
    ap.add_argument('--assert-export-root', default='')
    a = ap.parse_args()

    _ACTIVE_EXPORT_ROOT = a.assert_export_root
    if _ACTIVE_EXPORT_ROOT:
        assert_export_root(_ACTIVE_EXPORT_ROOT)
        print(f'EXPORT_ASSERT_OK root={os.path.realpath(_ACTIVE_EXPORT_ROOT)}', flush=True)

    assert data.data_prepare_cv is _to_data_prepare_cv, 'TO patch overwritten'
    if not os.environ.get('T07D_SMOKE'):
        assert a.iters == D7.ITERS and not a.fresh, 'production runs use pre-registered limit and stored TO T07c states'

    if a.cmd == 'selftest':
        run_selftest()
    elif a.cmd == 'init_fid64':
        a.q = 64
        run_init_fid64(a)
    elif a.cmd == 'stageA':
        run_stageA(a)
    elif a.cmd == 'stageB':
        run_stageB(a)
    elif a.cmd == 'timing':
        D7.timing(a)

    if _TO_CALL_LOG:
        print(f'TO_PREPROC {a.cmd} {a.model} q={a.q} s={a.seed} {_TO_CALL_LOG[-1]}', flush=True)
    print('done', flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == '__main__':
    main()
