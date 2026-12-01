#!/usr/bin/env python
"""
flq_svcheck.py -- results/2026-11_favourable_regime_large_q, RUNBOOK amendment 10: exact state vectors on CPUs for a
sample of pairs of training rows at 28 and 32 qubits, compared with the matrix product state kernel.

  python flq_svcheck.py --step selftest [--qs 12,16,20] [--rows 8]
      The memory-lean form against flq_kernels.sv_states_cpu on random angles (no project data): all pairs, with one
      block and with many blocks, with all states held and with two held at a time.
  python flq_svcheck.py --step unit --unit rad-dino:28:0 --rows 16 --both
      28 qubits: states by flq_kernels.sv_states_cpu (the exact routine of the gates); with --both the memory-lean
      form is run on the same pairs as well and compared with it.
  python flq_svcheck.py --step unit --unit rad-dino:32:0 --rows 4 --lean --max_states 2
      32 qubits: the memory-lean form only, at most two states in memory.

The state of a row is D P L D P L |0> (L: one-qubit gates Ry Rz H; P: the CX chain, a permutation of the basis; D:
the Rz layer, a diagonal).  The memory-lean form computes the same numbers: the first CX chain is written into the
product state while it is filled, the second layer of one-qubit gates (with the first Rz layer) is applied in place
in blocks, and the second CX chain and the last Rz layer are carried into the overlap of two rows, where a
permutation common to both rows drops out and the two diagonals become one weight per basis state.  Nothing is
truncated or sampled inside a state.

Output: one JSON of aggregates per unit under work/qtn_large_q/svcheck/parts (differences of kernel entries, counts,
seconds; no rows of data).
"""
import os
import sys

os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.dont_write_bytecode = True

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import flq_kernels as K  # noqa: E402

REPO = os.path.dirname(os.path.dirname(HERE))
SCR = os.path.join(REPO, 'work', 'qtn_large_q')
PROD = os.path.join(SCR, 'prod')
OUT = os.path.join(SCR, 'svcheck')
MODEL_LIST = ['medsiglip-448', 'rad-dino']
MODEL_LABEL = {'medsiglip-448': 'medsiglip-448-v2', 'rad-dino': 'rad-dino'}
CHI = 4
TOL = 1e-10                                   # the tolerance of the gates and of the check at 24 qubits (amendment 10)
DRAW = 16                                     # rows drawn per unit; a unit at 32 qubits uses the first four of them
BIT = np.array([[0, 1]], dtype=np.intp)
KC = 4                                        # qubits per fused gate, as flq_kernels.sv_states_cpu


def log(msg):
    print(msg, flush=True)


def cpu_model():
    try:
        with open('/proc/cpuinfo') as f:
            for line in f:
                if line.startswith('model name'):
                    return line.split(':', 1)[1].strip()
    except Exception:
        pass
    return ''


# ----------------------------------------------------------------------------- the memory-lean form
def _chain(table, start, ks, mode):
    """Vector over the bits ks (the first one most significant).  mode 'diff': product of table[k][b_k xor b_(k-1)]
    (start = the bit before the first one); mode 'parity': product of table[k][start xor b_first xor ... xor b_k].
    Returns the vector and, per element, the last bit ('diff') or the running parity ('parity')."""
    v = np.ones(1, dtype=np.complex128)
    c = np.array([start], dtype=np.intp)
    for k in ks:
        x = c[:, None] ^ BIT
        v = (v[:, None] * table[k][x]).reshape(-1)
        c = np.tile(np.array([0, 1], dtype=np.intp), len(c)) if mode == 'diff' else x.reshape(-1)
    return v, c


def lean_w(ang, out, threads, block_bits=24, chunk=2 ** 20):
    """w = L' P L |0> of one row into out (2^n): the state before the second CX chain and the last Rz layer (L' is
    the second layer of one-qubit gates with the first Rz layer in it).  In place; working memory: blocks only."""
    from threadpoolctl import threadpool_limits
    ang = np.asarray(ang, dtype=np.float64)
    n = len(ang)
    U, z = K.gate_parts(ang[None, :])
    u0 = U[0, :, :, 0]                                            # U|0> of every qubit
    V = U * z[:, :, None, :]
    m = min(n, block_bits)
    t = n - m
    c, last_top = _chain(u0, 0, range(0, t), 'diff')
    sub = [_chain(u0, pb, range(t, n), 'diff')[0] for pb in (0, 1)]
    w = out.reshape(2 ** t, 2 ** m)

    def fill(T):
        np.multiply(sub[last_top[T]], c[T], out=w[T])

    with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=threads) as ex:
        list(ex.map(fill, range(2 ** t)))
        q0 = 0
        while q0 < n:
            k = min(KC, n - q0)
            Mt = np.ascontiguousarray(K.fused(V, q0, k)[0].T)
            Kk, hi, lo = 2 ** k, 2 ** q0, 2 ** (n - q0 - k)
            a = out.reshape(hi, Kk, lo)
            ch = chunk                                            # basis states of the other qubits per task
            if lo >= ch:
                tasks = [(h, h + 1, c0, min(c0 + ch, lo)) for h in range(hi) for c0 in range(0, lo, ch)]
            else:
                dh = max(1, ch // lo)
                tasks = [(h0, min(h0 + dh, hi), 0, lo) for h0 in range(0, hi, dh)]

            def gate(tk, a=a, Mt=Mt, Kk=Kk):
                h0, h1, c0, c1 = tk
                s = a[h0:h1, :, c0:c1]
                x = np.ascontiguousarray(s.transpose(0, 2, 1)).reshape(-1, Kk)
                s[...] = (x @ Mt).reshape(h1 - h0, c1 - c0, Kk).transpose(0, 2, 1)

            list(ex.map(gate, tasks))
            q0 += k
    return z[0]


def lean_overlap(wx, wy, zx, zy, threads, block_bits=24):
    """<psi_x|psi_y> from the two vectors of lean_w and the Rz diagonals of the two rows: the sum over the basis
    states j of conj(wx[j]) wy[j] r(j), r(j) = product over the qubits q of conj(zx[q][p]) zy[q][p] with p the parity
    of the bits 0..q of j (the last Rz layer seen through the CX chain)."""
    n = len(zx)
    rho = np.conj(zx) * zy
    m = min(n, block_bits)
    t = n - m
    c, par_top = _chain(rho, 0, range(0, t), 'parity')
    sub = [_chain(rho, p, range(t, n), 'parity')[0] for p in (0, 1)]
    X, Y = wx.reshape(2 ** t, 2 ** m), wy.reshape(2 ** t, 2 ** m)

    def blk(T):
        return c[T] * np.vdot(X[T], Y[T] * sub[par_top[T]])

    with ThreadPoolExecutor(max_workers=threads) as ex:
        return complex(sum(ex.map(blk, range(2 ** t))))


def lean_kernel(A, threads, max_states=None, block_bits=24, chunk=2 ** 20, say=None):
    """|<psi_i|psi_j>|^2 for all pairs of the rows of A by the memory-lean form; at most max_states state vectors are
    in memory at a time (all rows if None).  Returns (K, number of states built)."""
    A = np.asarray(A, dtype=np.float64)
    R, n = A.shape
    D = 2 ** n
    cap = R if max_states is None else max(2, int(max_states))
    cache, zs, built = {}, {}, 0

    def need(i, keep):
        nonlocal built
        if i in cache:
            return
        if len(cache) < cap:
            buf = np.empty(D, dtype=np.complex128)
        else:
            buf = cache.pop(next(r for r in cache if r not in keep))      # the memory of a row that is not needed now
        t0 = time.time()
        zs[i] = lean_w(A[i], buf, threads, block_bits, chunk)
        cache[i] = buf
        built += 1
        if say:
            say(f'    state of row {i} built ({time.time() - t0:.0f}s; {built} built so far)')

    Kl = np.empty((R, R), dtype=np.float64)
    for i in range(R):
        js = list(range(i + 1, R))
        if i % 2 == 1:
            js = js[::-1]                                         # the row left in memory by the row before comes first
        need(i, set(js[:1]))
        Kl[i, i] = abs(lean_overlap(cache[i], cache[i], zs[i], zs[i], threads, block_bits)) ** 2
        for j in js:
            need(j, {i})
            Kl[i, j] = Kl[j, i] = abs(lean_overlap(cache[i], cache[j], zs[i], zs[j], threads, block_bits)) ** 2
    return Kl, built


# ----------------------------------------------------------------------------- steps
def selftest(qs, rows, threads):
    rng = np.random.RandomState(7)
    worst = 0.0
    for n in qs:
        A = rng.uniform(-1.0, 1.0, size=(rows, n))
        K_ref, _ = K.sv_gram_cpu(A, threads=threads, mem_bytes=24e9)
        res = {}
        for tag, kw in [('one block, all states held', dict(block_bits=24)), ('many blocks, small gate tasks, all states held', dict(block_bits=7, chunk=2 ** 5)),
                        ('many blocks, two states held', dict(block_bits=9, chunk=2 ** 9, max_states=2)), ('one block, two states held', dict(block_bits=24, max_states=2))]:
            Kl, built = lean_kernel(A, threads, **kw)
            res[tag] = (float(np.abs(Kl - K_ref).max()), built)
        K4, _ = K.mps_svd_gram(A, CHI)
        res['matrix product state against the memory-lean form'] = (float(np.abs(K4 - Kl).max()), 0)
        log(f'  q={n}, {rows} rows: largest |difference| to flq_kernels.sv_states_cpu: ' + '; '.join(f'{k} {v[0]:.2e} ({v[1]} states built)' for k, v in res.items()))
        worst = max(worst, max(v[0] for v in res.values()))
    ok = worst <= 1e-12
    log('selftest of the memory-lean form ' + ('passed' if ok else 'FAILED') + f': largest |difference| {worst:.2e} (limit 1e-12)')
    return ok


def step_unit(a):
    from threadpoolctl import threadpool_limits
    model, q, seed = a.unit.split(':')
    q, seed = int(q), int(seed)
    name = f'{MODEL_LABEL[model]}_bsp_r2_q{q}_s{seed}'
    os.makedirs(os.path.join(OUT, 'parts'), exist_ok=True)
    part = os.path.join(OUT, 'parts', name + '.json')
    if os.path.exists(part) and not a.redo:
        log(f'skip (done): {name}')
        return
    t0 = time.time()
    z = np.load(os.path.join(PROD, 'work', name + '.npz'), allow_pickle=False)
    F_tr = np.asarray(z['F_tr'], dtype=np.float64)
    N = len(F_tr)
    assert F_tr.shape[1] == q
    rng = np.random.RandomState(20261121 + 1000 * q + 10 * seed + MODEL_LIST.index(model))
    rows = np.sort(rng.choice(N, size=DRAW, replace=False)[:a.rows])
    A = F_tr[rows]
    R = len(rows)
    log(f'{name}: {R} training rows, {R * (R - 1) // 2} pairs, host={os.uname().nodename} cpu={cpu_model()} threads={a.threads}')
    off = ~np.eye(R, dtype=bool)
    out = {'model': MODEL_LABEL[model], 'variant': 'bsp_r2', 'q': q, 'seed': seed, 'n_train': int(N), 'n_rows': int(R), 'n_pairs': int(R * (R - 1) // 2), 'tolerance': TOL,
           'host': os.uname().nodename, 'cpu_model': cpu_model(), 'threads': int(a.threads), 'slurm_job': os.environ.get('SLURM_JOB_ID', '')}
    K4, i4 = K.mps_svd_gram(A, CHI)
    Km, _ = K.mpo_gram(A)
    out.update({'mps_discarded_weight_max': float(i4['mps_discarded_weight_max']), 'max_abs_mps_vs_tensor_network': float(np.abs(K4 - Km).max())})
    Kst = np.load(os.path.join(PROD, 'kernels', name + '_Kq.npy'), mmap_mode='r')
    Ks = np.array(Kst[np.ix_(rows, rows)], dtype=np.float64)        # the stored kernel of the unit (rounded, unit diagonal): what the fits used
    out['n_rounded_entries_differ_mps_here_vs_stored_kernel'] = int((K.as_stored(K4) != Ks).sum())
    Kx, routine = None, None
    if not a.lean:
        t = time.time()
        Kx, isv = K.sv_gram_cpu(A, threads=a.sv_threads, mem_bytes=a.mem_gb * 1e9, log=log)
        routine = 'exact state vectors, flq_kernels.sv_states_cpu'
        out.update({'sv_states_generated': int(isv['sv_states_generated']), 'sv_block_rows': int(isv['sv_block_rows']), 'sv_sec': round(time.time() - t, 1)})
    if a.lean or a.both:
        t = time.time()
        with threadpool_limits(limits=1):
            Kl, built = lean_kernel(A, a.threads, max_states=a.max_states, say=log)
        out.update({'lean_states_built': int(built), 'lean_max_states_in_memory': int(a.max_states or R), 'lean_sec': round(time.time() - t, 1),
                    'lean_max_abs_vs_mps_pairs': float(np.abs(Kl - K4)[off].max()), 'lean_max_abs_diag_minus_1': float(np.abs(np.diag(Kl) - 1.0).max())})
        if Kx is None:
            Kx, routine = Kl, 'exact state vectors, memory-lean form'
        else:
            # the criterion of amendment 10 is on the pairs; the diagonal (the squared norm of a state, a sum of 2^n positive terms) is kept beside it
            out['lean_max_abs_vs_sv_states_cpu'] = float(np.abs(Kl - Kx)[off].max())
            out['lean_max_abs_vs_sv_states_cpu_diagonal'] = float(np.abs(np.diag(Kl) - np.diag(Kx)).max())
            out['lean_agrees_with_sv_states_cpu_1e-12'] = int(out['lean_max_abs_vs_sv_states_cpu'] <= 1e-12)
            routine += ' (the memory-lean form on the same pairs as well)'
    out.update({'routine': routine, 'max_abs_state_vector_vs_mps': float(np.abs(Kx - K4)[off].max()), 'max_abs_state_vector_vs_tensor_network': float(np.abs(Kx - Km)[off].max()),
                'max_abs_diag_minus_1': float(np.abs(np.diag(Kx) - 1.0).max()),
                'n_rounded_entries_differ_state_vector_vs_stored_kernel': int((K.as_stored(Kx) != Ks)[off].sum()),
                'max_abs_rounded_state_vector_vs_stored_kernel': float(np.abs(K.as_stored(Kx) - Ks)[off].max()),
                'smallest_and_largest_entry_of_the_sample': [float(Kx[off].min()), float(Kx[off].max())]})
    out['within_tolerance'] = int(out['max_abs_state_vector_vs_mps'] <= TOL)
    out['sec'] = round(time.time() - t0, 1)
    out['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
    tmp = part + f'.tmp{os.getpid()}'
    with open(tmp, 'w') as f:
        json.dump(out, f)
    os.replace(tmp, part)
    log(f"{name}: {routine}; largest |difference| to the matrix product state {out['max_abs_state_vector_vs_mps']:.2e} (tolerance {TOL:.0e}: "
        f"{'within' if out['within_tolerance'] else 'EXCEEDED'}); rounded entries that differ from the stored kernel "
        f"{out['n_rounded_entries_differ_state_vector_vs_stored_kernel']} of {2 * out['n_pairs']} [{out['sec']:.0f}s]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--step', choices=['selftest', 'unit'], required=True)
    ap.add_argument('--qs', default='12,16,20')
    ap.add_argument('--unit', default=None)
    ap.add_argument('--rows', type=int, default=16)
    ap.add_argument('--lean', action='store_true', help='the memory-lean form only')
    ap.add_argument('--both', action='store_true', help='flq_kernels.sv_states_cpu and the memory-lean form on the same pairs')
    ap.add_argument('--max_states', type=int, default=None)
    ap.add_argument('--threads', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 4)))
    ap.add_argument('--sv_threads', type=int, default=2)
    ap.add_argument('--mem_gb', type=float, default=140.0)
    ap.add_argument('--redo', action='store_true', help='write the part file again')
    a = ap.parse_args()
    if a.step == 'selftest':
        if not selftest([int(x) for x in a.qs.split(',')], a.rows, a.threads):
            sys.exit(1)
    else:
        step_unit(a)
    log('step done')


if __name__ == '__main__':
    main()
