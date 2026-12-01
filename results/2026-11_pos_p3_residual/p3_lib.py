#!/usr/bin/env python
"""p3_lib.py -- shared constants and the circuits of results/2026-11_pos_p3_residual (RUNBOOK.md).
Exact state vectors on CPU through qml_exact.kernels.Sim; no quantum package needed."""
import importlib.util
import os

import numpy as np
from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
# qml_exact/kernels.py is loaded from its file: importing the package also runs qml_exact/data.py, which is not
# needed here and stalled on a file-system lookup on 15 Nov 2026.
_spec = importlib.util.spec_from_file_location('qml_exact_kernels_p3', os.path.join(REPO, 'qml_exact', 'kernels.py'))
kernels = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(kernels)

PRIV = '/orcd/pool/005/sebasmos/p3_residual'            # per-row working files, outside git
S5W = '/orcd/pool/005/sebasmos/s5_scale'                # stored pool of the larger-cohort round
BASE = '/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings'
CHEX = '/orcd/pool/006/lceli_shared/data/mimic-cxr-labels/mimic-cxr-2.0.0-chexpert.csv.gz'
SEED = 20261115
ENCS = ['rad-dino', 'medsiglip']
FINDINGS = ['Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema', 'Enlarged Cardiomediastinum', 'Fracture',
            'Lung Lesion', 'Lung Opacity', 'Pleural Effusion', 'Pleural Other', 'Pneumonia', 'Pneumothorax']
N_PAIRS_TRAIN, N_PAIRS_VAL = 1000, 1000
Q = 12
GRID_ROWS, GRID_COLS = 4, 3
BONDS = ([(r * GRID_COLS + c, r * GRID_COLS + c + 1) for r in range(GRID_ROWS) for c in range(GRID_COLS - 1)]
         + [(r * GRID_COLS + c, (r + 1) * GRID_COLS + c) for r in range(GRID_ROWS - 1) for c in range(GRID_COLS)])
FAMILIES = ['bsp_r2', 'bsp_r3', 'grid_r2', 'grid_r3']
SCALES = [0.25, 0.5, 1.0]
H2 = np.array([[1, 1], [1, -1]], dtype=np.complex128) / np.sqrt(2.0)


def slug(s):
    return s.replace(' ', '_')


def _bsp_chunk(A, reps, ent):
    """The block of qve.core.make_bsp_reps (H, Rz(a), Ry(a) on every qubit; CX chain; Rz(a) on every qubit)
    repeated `reps` times with the same angles.  ent=False drops the CX chain (a product state)."""
    S, n = A.shape
    sim = kernels.Sim(n)
    psi = sim.zero(S)
    U1 = [np.einsum('sab,sbc,cd->sad', sim.ry(A[:, q]), sim.rz(A[:, q]), H2) for q in range(n)]
    U2 = [sim.rz(A[:, q]) for q in range(n)]
    for _ in range(reps):
        for q in range(n):
            psi = sim.apply_1q(psi, q, U1[q])
        if ent:
            for i in range(n - 1):
                psi = sim.cx(psi, i, i + 1)
        for q in range(n):
            psi = sim.apply_1q(psi, q, U2[q])
    return psi


def _grid_chunk(U, reps, ent, s):
    """H on every qubit; then `reps` layers, layer l (from 1) = Rz(a) Ry(a) on every qubit with
    a = s (pi / reps) 2^(l-1) u, followed by CZ on every bond of the 4 x 3 grid.  ent=False drops the CZ gates."""
    S, n = U.shape
    sim = kernels.Sim(n)
    psi = sim.h_all(sim.zero(S))
    for l in range(reps):
        A = s * (np.pi / reps) * (2.0 ** l) * U
        for q in range(n):
            psi = sim.apply_1q(psi, q, np.einsum('sab,sbc->sac', sim.ry(A[:, q]), sim.rz(A[:, q])))
        if ent:
            for a, b in BONDS:
                psi = sim.cz(psi, a, b)
    return psi


def states(family, scale, ent, F, U, n_jobs=1, rows=100):
    """State vectors (S, 2^12).  bsp families read F (MinMax angles), grid families read U (quantile inputs)."""
    kind, reps = family.split('_r')
    reps = int(reps)
    X = F if kind == 'bsp' else U
    chunks = [X[a:a + rows] for a in range(0, len(X), rows)]
    if kind == 'bsp':
        out = Parallel(n_jobs=n_jobs, prefer='threads')(delayed(_bsp_chunk)(scale * c, reps, ent) for c in chunks)
    else:
        out = Parallel(n_jobs=n_jobs, prefer='threads')(delayed(_grid_chunk)(c, reps, ent, scale) for c in chunks)
    return np.concatenate(out)


def gram(psi):
    """|<psi_i|psi_j>|^2, 8 decimals, unit diagonal (the convention of qml_exact.kernels.fidelity_kernel)."""
    return kernels.fidelity_kernel(psi, psi, chunk=500, unit_diag=True)


def self_test():
    """Circuit checks on random inputs, before any data is read.  Returns a list of (name, value, ok)."""
    rng = np.random.RandomState(0)
    out = []
    for n in (4, 6):
        A = rng.uniform(-1, 1, size=(5, n))
        sim = kernels.Sim(n)
        for reps in (1, 2, 3):
            d = float(np.abs(_bsp_chunk(A, reps, True) - sim.bsp_reps(A, reps)).max())
            out.append((f'bsp_r{reps}_n{n}_max_abs_diff_to_repository_circuit', d, d < 1e-12))
        d = float(np.abs(_bsp_chunk(A, 1, True) - kernels.bsp_statevectors(A)).max())
        out.append((f'bsp_r1_n{n}_max_abs_diff_to_paper_circuit', d, d < 1e-12))
    A = rng.uniform(-1, 1, size=(6, Q))
    for fam in FAMILIES:
        for ent in (True, False):
            psi = states(fam, 1.0, ent, A, A)
            d = float(np.abs((np.abs(psi) ** 2).sum(1) - 1).max())
            out.append((f'{fam}_ent{int(ent)}_norm_error', d, d < 1e-10))
        # without entanglers the kernel must equal a product of single-qubit kernels
        K = np.abs(states(fam, 1.0, False, A, A) @ states(fam, 1.0, False, A, A).conj().T) ** 2
        Kp = np.ones_like(K)
        for q in range(Q):
            B = np.zeros_like(A)
            B[:, 0] = A[:, q]
            kind, reps = fam.split('_r')
            if kind == 'bsp':
                p1 = _bsp_chunk(B[:, :1], int(reps), False)
            else:
                p1 = _grid_chunk(B[:, :1], int(reps), False, 1.0)
            Kp *= np.abs(p1 @ p1.conj().T) ** 2
        d = float(np.abs(K - Kp).max())
        out.append((f'{fam}_no_entangler_equals_product_kernel_max_abs_diff', d, d < 1e-10))
        Ke = np.abs(states(fam, 1.0, True, A, A) @ states(fam, 1.0, True, A, A).conj().T) ** 2
        d = float(np.abs(Ke - K).max())
        out.append((f'{fam}_entangler_changes_kernel_max_abs_diff', d, d > 1e-3))
    assert len(BONDS) == 17
    return out


if __name__ == '__main__':
    for name, v, ok in self_test():
        print(f'{name},{v:.3e},{int(ok)}')
