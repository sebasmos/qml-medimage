#!/usr/bin/env python
"""
t07c_to_run.py -- Train-only (TO) refit wrapper for results/2026-11_trained_circuit_t07c_train_only (GAP-4a, post hoc).

Imports results/2026-11_trained_circuit_t07c/run_t07c.py unchanged and changes ONLY the MinMax fit line:
qml_exact.data.data_prepare_cv is wrapped to pass fix_leakage=True (unclipped test angles, identical to
results/2026-11_method_hybrid_kernels_pqk/run_r4.py:677-679 mode m22b).

  python t07c_to_run.py selftest
  python t07c_to_run.py stage1 --model rad-dino --q 8 --seed 0 --gain 0.2
  python t07c_to_run.py stage2 --model rad-dino --q 8 --seed 0
  python t07c_to_run.py timing --model rad-dino --q 64
"""
import argparse
import os
import socket
import sys
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
REPO = os.path.dirname(RES)
T7C = os.path.join(RES, '2026-11_trained_circuit_t07c')
HK = os.path.join(RES, '2026-11_method_hybrid_kernels_pqk')

os.environ.setdefault('T07C_ROOT', HERE)
os.environ.setdefault('T07C_PRIV', os.path.join(REPO, 'work', 't07c_to_private'))

for p in (REPO, HK, T7C):
    if p not in sys.path:
        sys.path.insert(0, p)

# Import hybrid-kernel modules first so run.py finishes binding qve/process.py::data_prepare_cv
import run as s1  # noqa: E402
import run_b as RB  # noqa: E402
import run_r4 as R  # noqa: E402
import run_r4b as B4  # noqa: E402
from qml_exact import data  # noqa: E402
import run_t07c as C7  # noqa: E402

# One-line MinMax fit change: fit MinMaxScaler(-1, 1) on training rows only, test angles NOT clipped
_ORIG_DATA_PREPARE_CV = data.data_prepare_cv
_TO_CALL_LOG = []


def _to_data_prepare_cv(n_dim, tr, te, fix_leakage=False, pi_angles=False):
    Ftr, Fte = _ORIG_DATA_PREPARE_CV(n_dim, tr, te, fix_leakage=True, pi_angles=pi_angles)
    _TO_CALL_LOG.append({
        'q': int(n_dim),
        'max_abs_Ftr': float(np.max(np.abs(Ftr))),
        'max_abs_Fte': float(np.max(np.abs(Fte))),
        'n_te_outside_unit': int(np.sum(np.abs(Fte) > 1.0 + 1e-12)),
    })
    return Ftr, Fte


data.data_prepare_cv = _to_data_prepare_cv


def assert_export_root(export_root):
    """Fail if any project module loaded outside export_root."""
    want = os.path.realpath(export_root)
    checked = {}
    for name in ('qml_exact.data', 'qml_exact.kernels', 'run', 'run_b', 'run_r4', 'run_r4b', 'run_t07c'):
        mod = sys.modules.get(name)
        assert mod is not None, f'Module {name} not loaded'
        path = os.path.realpath(getattr(mod, '__file__', ''))
        assert path.startswith(want + os.sep) or path == want, f'Module {name} loaded outside export: {path} vs {want}'
        checked[name] = path
    qve_path = os.path.realpath(_ORIG_DATA_PREPARE_CV.__code__.co_filename)
    assert qve_path.startswith(want + os.sep), f'qve/process.py loaded outside export: {qve_path} vs {want}'
    this_path = os.path.realpath(__file__)
    assert this_path.startswith(want + os.sep), f't07c_to_run loaded outside export: {this_path} vs {want}'
    checked['t07c_to_run'] = this_path
    print(f'EXPORT_ASSERT_OK root={want} modules={len(checked)}', flush=True)


def annotate_node(csv_path):
    """Record execution hostname in the part CSV without altering any numeric column."""
    if not os.path.exists(csv_path):
        return
    df = pd.read_csv(csv_path)
    if 'slurm_node' not in df.columns:
        df['slurm_node'] = socket.gethostname()
        df.to_csv(csv_path + '.tmp', index=False)
        os.replace(csv_path + '.tmp', csv_path)


def run_selftest():
    C7.selftest()
    # Verify exact 1-line TO unclipped behaviour on synthetic outlier + real out-of-design seed 17 (q=4, q=64)
    rng = np.random.RandomState(0)
    Xs_tr = rng.randn(80, 12)
    Xs_te = rng.randn(20, 12)
    Xs_te[0] = 10.0  # guaranteed outside training min/max
    Fs_tr_to, Fs_te_to = data.prepare_features(4, Xs_tr, Xs_te)
    Fs_tr_ref, Fs_te_ref = _ORIG_DATA_PREPARE_CV(4, Xs_tr, Xs_te, fix_leakage=True, pi_angles=False)
    Fs_tr_t, Fs_te_t = _ORIG_DATA_PREPARE_CV(4, Xs_tr, Xs_te, fix_leakage=False, pi_angles=False)
    assert np.array_equal(Fs_tr_to, Fs_tr_ref) and np.array_equal(Fs_te_to, Fs_te_ref), 'Synthetic TO mismatch'
    assert not np.array_equal(Fs_tr_to, Fs_tr_t), 'Synthetic TO matched T unexpectedly'
    assert float(np.max(np.abs(Fs_te_to))) > 1.0 + 1e-6, 'Synthetic test angles appear clipped'

    X, y = RB.load_xy('rad-dino', 17, 'insurance')
    Xtr, ytr, _, _, Xte, yte = data.split_like_qsvm(X, y, 17)
    for q_chk in (4, 64):
        Ftr_to, Fte_to = data.prepare_features(q_chk, Xtr, Xte)
        Ftr_ref, Fte_ref = _ORIG_DATA_PREPARE_CV(q_chk, Xtr, Xte, fix_leakage=True, pi_angles=False)
        Ftr_t, Fte_t = _ORIG_DATA_PREPARE_CV(q_chk, Xtr, Xte, fix_leakage=False, pi_angles=False)
        assert np.array_equal(Ftr_to, Ftr_ref) and np.array_equal(Fte_to, Fte_ref), f'TO mismatch at q={q_chk}'
        last = _TO_CALL_LOG[-1]
        print(
            f"to_selftest q={q_chk}: eq_T={np.array_equal(Ftr_to, Ftr_t)} "
            f"max_abs_Ftr={last['max_abs_Ftr']:.6f} max_abs_Fte={last['max_abs_Fte']:.6f} "
            f"n_te_outside_unit={last['n_te_outside_unit']}",
            flush=True,
        )
        if q_chk == 64:
            assert not np.array_equal(Ftr_to, Ftr_t) and last['max_abs_Fte'] > 1.0, 'Expected unclipped TO diff at q=64'
    print('to_selftest passed', flush=True)


def main():
    warnings.filterwarnings('ignore')
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['selftest', 'stage1', 'stage2', 'timing'])
    ap.add_argument('--model', default='rad-dino')
    ap.add_argument('--q', type=int, default=8)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--gain', type=float, default=0.2)
    ap.add_argument('--assert-export-root', default='')
    a = ap.parse_args()

    if a.assert_export_root:
        assert_export_root(a.assert_export_root)

    assert data.data_prepare_cv is _to_data_prepare_cv, 'TO data_prepare_cv patch was overwritten'
    if a.cmd != 'selftest':
        assert a.gain in C7.GAINS, 'gain outside the pre-registered sweep'

    if a.cmd == 'selftest':
        run_selftest()
    elif a.cmd == 'stage1':
        out_csv = os.path.join(C7.ROOT, 'parts_stage1', f's1_{a.model}_q{a.q}_s{a.seed}_g{a.gain}.csv')
        pre_exists = os.path.exists(out_csv)
        C7.stage1(a)
        if not pre_exists:
            assert len(_TO_CALL_LOG) >= 1, 'stage1 did not call TO data_prepare_cv'
            print(f'TO_PREPROC stage1 {a.model} q={a.q} s={a.seed} g={a.gain} {_TO_CALL_LOG[-1]}', flush=True)
        annotate_node(out_csv)
    elif a.cmd == 'stage2':
        out_csv = os.path.join(C7.ROOT, 'parts_stage2', f'res_{a.model}_q{a.q}_insurance_none_n0_d0_s{a.seed}.csv')
        pre_exists = os.path.exists(out_csv)
        C7.stage2(a)
        if not pre_exists and os.path.exists(out_csv):
            assert len(_TO_CALL_LOG) >= 1, 'stage2 did not call TO data_prepare_cv'
            print(f'TO_PREPROC stage2 {a.model} q={a.q} s={a.seed} {_TO_CALL_LOG[-1]}', flush=True)
        annotate_node(out_csv)
    elif a.cmd == 'timing':
        C7.timing(a)
        assert len(_TO_CALL_LOG) >= 1, 'timing did not call TO data_prepare_cv'
        print(f'TO_PREPROC timing {a.model} q={a.q} {_TO_CALL_LOG[-1]}', flush=True)

    print('done', flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == '__main__':
    main()
