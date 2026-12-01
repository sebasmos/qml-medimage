#!/usr/bin/env python
"""
flq_kernels.py -- results/2026-11_favourable_regime_large_q: the fidelity kernel |<psi(x)|psi(y)>|^2 of the
two-repetition feature map (`bsp_r2` of qml_exact.kernels: the block [H on every qubit; Rz(x_q) then Ry(x_q) on
qubit q; CX chain cx(i, i+1) for i = 0..n-2; Rz(x_q) on qubit q] applied twice with the same angles) at any qubit
count, by three routines that share no simulation code.

  sv_gram(F)            exact state vectors on one GPU (cupy, complex128), Gram matrix in blocks of rows so that the
                        memory stays bounded; unrounded entries.
  mps_svd_states(F, chi) matrix product state, gate by gate, every CX followed by an SVD that keeps at most chi
                        singular values; the discarded weight is returned per row.
  mpo_tensors(F)        the same state written down as a tensor network without any simulation: each CX chain is a
                        matrix product operator of bond dimension 2, so two repetitions on a product state give a
                        matrix product state of bond dimension 4 with nothing discarded.
  mps_gram(Ta, Tb)      |overlap|^2 of two sets of matrix product states, unrounded.

Conventions of qml_exact.kernels.Sim: qubit 0 is the most significant bit of the basis index; Rz(t) = diag(e^{-it/2},
e^{it/2}); Ry(t) = [[c, -s], [s, c]].  The stored convention for the kernel a model is fitted on (rounded to 8
decimals, unit diagonal) is applied by `as_stored`.

No project data is read here.  `python flq_kernels.py --selftest` compares the three routines with the stored
state-vector code (qml_exact.kernels.Sim.bsp_reps) on random angles.
"""
import argparse
import os
import sys
import time

import numpy as np

SQ2 = np.sqrt(2.0)


# ----------------------------------------------------------------------------- gates of one row (host, numpy)
def gate_parts(A):
    """A: angles (S, n).  Returns U (S, n, 2, 2) = Ry(a) Rz(a) H and z (S, n, 2) = diagonal of Rz(a)."""
    A = np.asarray(A, dtype=np.float64)
    half = A / 2.0
    c, s = np.cos(half), np.sin(half)
    em, ep = np.exp(-1j * half), np.exp(1j * half)
    U = np.empty(A.shape + (2, 2), dtype=np.complex128)
    U[..., 0, 0] = (c * em - s * ep) / SQ2
    U[..., 0, 1] = (c * em + s * ep) / SQ2
    U[..., 1, 0] = (s * em + c * ep) / SQ2
    U[..., 1, 1] = (s * em - c * ep) / SQ2
    z = np.stack([em, ep], axis=-1)
    return U, z


def as_stored(K_raw, unit_diag=True):
    """The stored convention (qml_exact.kernels.fidelity_kernel): rounded to 8 decimals, unit diagonal."""
    K = np.round(np.asarray(K_raw, dtype=np.float64), 8)
    if unit_diag:
        np.fill_diagonal(K, 1.0)
    return K


# ----------------------------------------------------------------------------- exact state vectors on a GPU
_SRC = r'''
extern "C" {

__global__ void prod_gray(double* out, const double* th, const double* tl, long long S, long long D, int n_lo)
{
    // out[s, b] = prod_q u[s, q, c_q] with c = b ^ (b >> 1): the product state after the CX chain.  The product over
    // the qubits is read from two tables, th[s, c >> n_lo] (first qubits) and tl[s, c & mask] (last n_lo qubits).
    long long tid = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    if (tid >= S * D) return;
    long long s = tid / D, b = tid % D;
    long long c = b ^ (b >> 1);
    long long L = 1LL << n_lo, H = D >> n_lo;
    const double* a = th + 2 * (s * H + (c >> n_lo));
    const double* w = tl + 2 * (s * L + (c & (L - 1LL)));
    out[2 * tid] = a[0] * w[0] - a[1] * w[1];
    out[2 * tid + 1] = a[0] * w[1] + a[1] * w[0];
}

__global__ void gather_gray_phase(double* out, const double* in, const double* ph, const double* pl, long long S, long long D, int n_lo)
{
    // the CX chain as a permutation of the basis, then the last Rz layer: out[s, b] = in[s, b ^ (b >> 1)] * z(b),
    // z(b) = prod_q z[s, q, b_q] read from the two tables ph[s, b >> n_lo] and pl[s, b & mask]
    long long tid = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    if (tid >= S * D) return;
    long long s = tid / D, b = tid % D;
    long long src = s * D + (b ^ (b >> 1));
    long long L = 1LL << n_lo, H = D >> n_lo;
    const double* a = ph + 2 * (s * H + (b >> n_lo));
    const double* w = pl + 2 * (s * L + (b & (L - 1LL)));
    double zr = a[0] * w[0] - a[1] * w[1], zi = a[0] * w[1] + a[1] * w[0];
    double re = in[2 * src], im = in[2 * src + 1];
    out[2 * tid] = re * zr - im * zi;
    out[2 * tid + 1] = re * zi + im * zr;
}

__global__ void apply_kq(double* psi, const double* M, long long S, long long D, int lo_bits, int k)
{
    // one K x K matrix per row (K = 2^k, k <= 4) on k neighbouring qubits; lo_bits = number of qubits after the group
    const long long K = 1LL << k;
    const long long G = D >> k;
    long long tid = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    if (tid >= S * G) return;
    long long s = tid / G, g = tid % G;
    long long lo = g & ((1LL << lo_bits) - 1LL);
    long long hi = g >> lo_bits;
    long long base = s * D + ((hi << (lo_bits + k)) | lo);
    double xr[16], xi[16];
    for (long long j = 0; j < K; ++j) {
        long long idx = base + (j << lo_bits);
        xr[j] = psi[2 * idx];
        xi[j] = psi[2 * idx + 1];
    }
    const double* Ms = M + s * K * K * 2;
    for (long long i = 0; i < K; ++i) {
        double ar = 0.0, ai = 0.0;
        for (long long j = 0; j < K; ++j) {
            double mr = Ms[2 * (i * K + j)], mi = Ms[2 * (i * K + j) + 1];
            ar += mr * xr[j] - mi * xi[j];
            ai += mr * xi[j] + mi * xr[j];
        }
        long long idx = base + (i << lo_bits);
        psi[2 * idx] = ar;
        psi[2 * idx + 1] = ai;
    }
}

}
'''
_MOD = None
THREADS = 256
KQ = 4                                        # qubits per fused gate


def _mod():
    global _MOD
    if _MOD is None:
        import cupy as cp
        _MOD = cp.RawModule(code=_SRC)
    return _MOD


def _launch(name, n_threads, args):
    f = _mod().get_function(name)
    f((int(-(-n_threads // THREADS)),), (THREADS,), args)


def fused(V, q0, k):
    """Kronecker product of the 2 x 2 matrices of qubits q0 .. q0 + k - 1 (q0 most significant): (S, 2^k, 2^k)."""
    M = V[:, q0]
    for q in range(q0 + 1, q0 + k):
        d = M.shape[1]
        M = np.einsum('sab,scd->sacbd', M, V[:, q]).reshape(len(V), 2 * d, 2 * d)
    return np.ascontiguousarray(M)


def half_tables(w, n_hi):
    """w: (S, n, 2) one factor per row, qubit and bit.  Tables of the products over the first n_hi qubits and over
    the others, indexed by the bits of those qubits (first qubit most significant): (S, 2^n_hi), (S, 2^(n - n_hi))."""
    S, n = w.shape[0], w.shape[1]

    def prod(q0, q1):
        t = np.ones((S, 1), dtype=np.complex128)
        for q in range(q0, q1):
            t = (t[:, :, None] * w[:, q, None, :]).reshape(S, -1)
        return np.ascontiguousarray(t)
    return prod(0, n_hi), prod(n_hi, n)


def sv_states(A, out, tmp):
    """State vectors of the rows A (S, n) into the cupy array out (S, 2^n); tmp is a work array of the same shape.
    psi = D P L D P L |0> with L the layer of one-qubit gates Ry Rz H, P the CX chain and D the last Rz layer.
    The first L on |0> is a product state; the first D is merged into the second L."""
    import cupy as cp
    S, n = A.shape
    D = 2 ** n
    n_hi = n // 2
    n_lo = n - n_hi
    U, z = gate_parts(A)
    th, tl = half_tables(U[:, :, :, 0], n_hi)                           # U |0> on every qubit
    ph, pl = half_tables(z, n_hi)                                       # diagonal of the last Rz layer
    V = U * z[:, :, None, :]                                             # U diag(z): columns scaled
    _launch('prod_gray', S * D, (tmp, cp.asarray(th), cp.asarray(tl), np.int64(S), np.int64(D), np.int32(n_lo)))
    q0 = 0
    while q0 < n:
        k = min(KQ, n - q0)
        M = cp.asarray(fused(V, q0, k))
        _launch('apply_kq', S * (D >> k), (tmp, M, np.int64(S), np.int64(D), np.int32(n - q0 - k), np.int32(k)))
        q0 += k
    _launch('gather_gray_phase', S * D, (out, tmp, cp.asarray(ph), cp.asarray(pl), np.int64(S), np.int64(D), np.int32(n_lo)))


def sv_plan(N, n, free_bytes, frac=0.90, temp_bytes=4e9):
    """(rows held in the large block, rows per sub-batch).  The large block, one sub-batch of further rows and one
    work array of the same size must fit in frac of the free memory."""
    per = 16.0 * 2 ** n
    sb = int(max(1, min(64, temp_bytes // per)))
    cap = int((free_bytes * frac) // per)
    if N + sb <= cap:
        return N, sb
    if cap - 2 * sb < 1:
        raise MemoryError(f'{n} qubits: one state vector takes {per / 2 ** 30:.1f} GiB, {free_bytes / 2 ** 30:.1f} GiB free')
    return cap - 2 * sb, sb


def sv_gram(F, log=None, block=None):
    """|<psi_i|psi_j>|^2 for all rows of F (N, n) by exact state vectors on the current GPU; unrounded (N, N)
    float64 on the host.  A large block of rows is held on the GPU; the rows after it are generated again in
    sub-batches and overlapped with the block, so the memory is bounded and every pair is computed once.
    Returns (K, info)."""
    import cupy as cp
    from cupy import cublas
    F = np.asarray(F, dtype=np.float64)
    N, n = F.shape
    D = 2 ** n
    pool = cp.get_default_memory_pool()
    pool.free_all_blocks()
    free, total = cp.cuda.Device().mem_info
    a, sb = sv_plan(N, n, free)
    if block is not None:
        a = min(a, int(block))
    t0 = time.time()
    tmp = cp.empty((sb, D), dtype=cp.complex128)
    bufA = cp.empty((a, D), dtype=cp.complex128)
    bufB = cp.empty((sb, D), dtype=cp.complex128) if a < N else None

    def ovl(X, Y):
        # <x_i|y_j> = sum_d conj(X[i, d]) Y[j, d]; the transposed views are Fortran-contiguous, so nothing is copied
        return cublas.gemm('H', 'N', X.T, Y.T)

    K = np.empty((N, N), dtype=np.float64)
    n_gen = 0
    for i0 in range(0, N, a):
        i1 = min(i0 + a, N)
        for s in range(i0, i1, sb):
            e = min(s + sb, i1)
            sv_states(F[s:e], bufA[s - i0:e - i0], tmp[:e - s])
        n_gen += i1 - i0
        X = bufA[:i1 - i0]
        O = ovl(X, X)
        K[i0:i1, i0:i1] = cp.asnumpy(O.real ** 2 + O.imag ** 2)
        for j0 in range(i1, N, sb):
            j1 = min(j0 + sb, N)
            sv_states(F[j0:j1], bufB[:j1 - j0], tmp[:j1 - j0])
            n_gen += j1 - j0
            O = ovl(X, bufB[:j1 - j0])
            blk = cp.asnumpy(O.real ** 2 + O.imag ** 2)
            K[i0:i1, j0:j1] = blk
            K[j0:j1, i0:i1] = blk.T
        if log:
            log(f'    state vectors: rows {i0}-{i1 - 1} of {N} done, {time.time() - t0:.0f}s')
    del tmp, bufA, bufB
    pool.free_all_blocks()
    info = {'sv_block_rows': int(a), 'sv_sub_batch': int(sb), 'sv_states_generated': int(n_gen), 'sv_sec': round(time.time() - t0, 1),
            'sv_gpu_free_gib': round(free / 2 ** 30, 1), 'sv_gpu_total_gib': round(total / 2 ** 30, 1),
            'sv_max_abs_diag_minus_1': float(np.max(np.abs(np.diag(K) - 1.0)))}
    return K, info


# ----------------------------------------------------------------------------- exact state vectors on CPUs
KC = 4                                        # qubits per fused gate on the CPU


def sv_states_cpu(A, out, threads=1):
    """State vectors of the rows A (S, n) into out (S, 2^n), numpy, one row per thread.  The same decomposition as
    sv_states (psi = D P L D P L |0>), written with numpy operations only; it shares no code with the GPU kernels."""
    from concurrent.futures import ThreadPoolExecutor
    A = np.asarray(A, dtype=np.float64)
    S, n = A.shape
    D = 2 ** n
    U, z = gate_parts(A)
    V = U * z[:, :, None, :]
    idx = np.arange(D, dtype=np.int64)
    gray = idx ^ (idx >> 1)
    del idx
    groups, q0 = [], 0
    while q0 < n:
        k = min(KC, n - q0)
        groups.append((q0, k))
        q0 += k

    def one(s):
        p = np.ones(1, dtype=np.complex128)
        for q in range(n):                                               # product state U|0> on every qubit, qubit 0 slowest
            p = (p[:, None] * U[s, q, :, 0][None, :]).reshape(-1)
        psi = p[gray]                                                    # CX chain
        for q0_, k in groups:                                            # second layer of one-qubit gates (with the first Rz layer)
            M = fused(V[s:s + 1], q0_, k)[0]
            hi, lo, Kk = 2 ** q0_, 2 ** (n - q0_ - k), 2 ** k
            if q0_ == 0:
                psi = (M @ psi.reshape(Kk, lo)).reshape(-1)
            else:
                x = np.ascontiguousarray(psi.reshape(hi, Kk, lo).transpose(1, 0, 2)).reshape(Kk, hi * lo)
                x = M @ x
                psi = np.ascontiguousarray(x.reshape(Kk, hi, lo).transpose(1, 0, 2)).reshape(-1)
        psi = psi[gray]                                                  # CX chain
        ph = np.ones(1, dtype=np.complex128)
        for q in range(n):                                               # last Rz layer
            ph = (ph[:, None] * z[s, q][None, :]).reshape(-1)
        np.multiply(psi, ph, out=out[s])

    if threads <= 1:
        for s in range(S):
            one(s)
    else:
        with ThreadPoolExecutor(max_workers=threads) as ex:
            list(ex.map(one, range(S)))


def sv_gram_cpu(F, threads=1, mem_bytes=32e9, log=None, block=None):
    """|<psi_i|psi_j>|^2 for all rows of F by exact state vectors on CPUs; unrounded (N, N).  Two blocks of rows are
    held in memory at a time (one if everything fits in mem_bytes)."""
    from scipy.linalg import blas
    from threadpoolctl import threadpool_limits
    F = np.asarray(F, dtype=np.float64)
    N, n = F.shape
    D = 2 ** n
    per = 16.0 * D
    cap = int((mem_bytes * 0.9 - 6.0 * per * threads) // per)
    if cap < 2:
        raise MemoryError(f'{n} qubits: one state vector takes {per / 2 ** 30:.2f} GiB, {mem_bytes / 2 ** 30:.0f} GiB allowed')
    a = N if N <= cap else cap // 2
    if block is not None:
        a = min(a, int(block))
    t0 = time.time()
    bufA = np.empty((a, D), dtype=np.complex128)
    bufB = np.empty((a, D), dtype=np.complex128) if a < N else None

    def fill(buf, lo, hi):
        with threadpool_limits(limits=1):
            sv_states_cpu(F[lo:hi], buf[:hi - lo], threads=threads)

    K = np.empty((N, N), dtype=np.float64)
    starts = list(range(0, N, a))
    n_gen = 0
    for i0 in starts:
        i1 = min(i0 + a, N)
        fill(bufA, i0, i1)
        n_gen += i1 - i0
        X = bufA[:i1 - i0]
        with threadpool_limits(limits=threads):
            O = blas.zherk(1.0, X.T, trans=2)                           # upper triangle of conj(X) X^T
        blk = O.real ** 2 + O.imag ** 2
        blk = np.triu(blk) + np.triu(blk, 1).T
        K[i0:i1, i0:i1] = blk
        for j0 in starts:
            if j0 <= i0:
                continue
            j1 = min(j0 + a, N)
            fill(bufB, j0, j1)
            n_gen += j1 - j0
            with threadpool_limits(limits=threads):
                O = blas.zgemm(1.0, X.T, bufB[:j1 - j0].T, trans_a=2, trans_b=0)   # <x_i|y_j>, nothing copied
            blk = O.real ** 2 + O.imag ** 2
            K[i0:i1, j0:j1] = blk
            K[j0:j1, i0:i1] = blk.T
        if log:
            log(f'    state vectors (CPU): rows {i0}-{i1 - 1} of {N} done, {time.time() - t0:.0f}s')
    del bufA, bufB
    info = {'sv_block_rows': int(a), 'sv_states_generated': int(n_gen), 'sv_sec': round(time.time() - t0, 1), 'sv_threads': int(threads),
            'sv_mem_allowed_gib': round(mem_bytes / 2 ** 30, 1), 'sv_max_abs_diag_minus_1': float(np.max(np.abs(np.diag(K) - 1.0)))}
    return K, info


# ----------------------------------------------------------------------------- matrix product state, gate by gate
def mps_svd_states(F, chi, sweep_back=True):
    """Gate-by-gate simulation of the circuit on the rows of F (S, n) as matrix product states with bond dimension
    chi (tensors padded with zeros to (S, chi, 2, chi)).  One-qubit gates act on the physical index.  Each CX of the
    chain is applied to the two-site tensor, which is then split by an SVD that keeps the chi largest singular
    values; before the second chain the orthogonality centre is moved back to the first site so that every
    truncation is made in canonical form.  Returns (list of n tensors, discarded weight per row = sum over all
    splits of the squared singular values dropped, relative to the squared norm at that split)."""
    F = np.asarray(F, dtype=np.float64)
    S, n = F.shape
    U, z = gate_parts(F)
    T = []
    for q in range(n):
        t = np.zeros((S, chi, 2, chi), dtype=np.complex128)
        t[:, 0, 0, 0] = 1.0
        T.append(t)
    disc = np.zeros(S)
    for rep in range(2):
        for q in range(n):
            T[q] = np.einsum('sab,slbr->slar', U[:, q], T[q])
        if rep == 1 and sweep_back:
            for q in range(n - 1, 0, -1):
                M = T[q].reshape(S, chi, 2 * chi)
                u, s, vh = np.linalg.svd(M, full_matrices=False)          # u (S, chi, chi), vh (S, chi, 2 chi)
                T[q] = vh.reshape(S, chi, 2, chi)
                T[q - 1] = np.einsum('slar,srk->slak', T[q - 1], u * s[:, None, :])
        for q in range(n - 1):
            th = np.einsum('slar,srbm->slabm', T[q], T[q + 1])            # (S, chi, 2, 2, chi)
            th[:, :, 1] = th[:, :, 1, ::-1].copy()                        # CX: control q, target q + 1
            u, s, vh = np.linalg.svd(th.reshape(S, 2 * chi, 2 * chi), full_matrices=False)
            w = s ** 2
            disc += w[:, chi:].sum(axis=1) / w.sum(axis=1)
            T[q] = np.ascontiguousarray(u[:, :, :chi]).reshape(S, chi, 2, chi)
            T[q + 1] = (s[:, :chi, None] * vh[:, :chi, :]).reshape(S, chi, 2, chi)
        for q in range(n):
            T[q] = T[q] * z[:, q][:, None, :, None]
    return T, disc


def mpo_tensors(F):
    """The state as an exact matrix product state of bond dimension 4, read off the circuit (no simulation, no
    truncation).  With u = U|0>, z the Rz diagonal, bond index 2 a + a2 on the left and 2 r + r2 on the right:
        A_q[(a, a2), t, (r, r2)] = delta(r2, t) z_q(t) U_q[t xor a2, r] z_q(r) u_q(r xor a).
    a and r carry the output bit of the first CX chain, a2 and r2 that of the second.  Left boundary: index 0.
    Right boundary: sum over the index."""
    F = np.asarray(F, dtype=np.float64)
    S, n = F.shape
    U, z = gate_parts(F)
    T = []
    for q in range(n):
        t_ = np.zeros((S, 4, 2, 4), dtype=np.complex128)
        for a in (0, 1):
            for a2 in (0, 1):
                for t in (0, 1):
                    for r in (0, 1):
                        t_[:, 2 * a + a2, t, 2 * r + t] = z[:, q, t] * U[:, q, t ^ a2, r] * z[:, q, r] * U[:, q, r ^ a, 0]
        T.append(t_)
    return T


def mps_overlaps(Ta, Tb, boundary, xp=np, rows=64, log=None):
    """<psi_a_i|psi_b_j> for all pairs (complex, (Na, Nb)).  boundary: 'first' (gate-by-gate tensors: index 0 at
    both ends) or 'sum' (mpo_tensors: index 0 on the left, sum on the right)."""
    n = len(Ta)
    Na, Nb, chi = Ta[0].shape[0], Tb[0].shape[0], Ta[0].shape[1]
    Tb_x = [xp.asarray(t) for t in Tb]
    out = np.empty((Na, Nb), dtype=np.complex128)
    t0 = time.time()
    for i0 in range(0, Na, rows):
        i1 = min(i0 + rows, Na)
        R = i1 - i0
        v = xp.zeros((R, Nb, chi, chi), dtype=xp.complex128)
        v[:, :, 0, 0] = 1.0
        for q in range(n):
            ta = xp.conj(xp.asarray(Ta[q][i0:i1]))
            acc = None
            for t in (0, 1):
                w = xp.matmul(v, Tb_x[q][None, :, :, t, :])                            # sum_b v[a, b] B[b, t, d]
                w = xp.matmul(xp.swapaxes(ta[:, None, :, t, :], -1, -2), w)            # sum_a conj(A[a, t, c]) w[a, d]
                acc = w if acc is None else acc + w
            v = acc
        o = v[:, :, 0, 0] if boundary == 'first' else v.sum(axis=(2, 3))
        out[i0:i1] = o.get() if hasattr(o, 'get') else o
        if log and (i0 // rows) % 8 == 0:
            log(f'    matrix product states: rows {i0}-{i1 - 1} of {Na}, {time.time() - t0:.0f}s')
    return out


def mps_gram(Ta, Tb, boundary, xp=np, rows=64, log=None):
    o = mps_overlaps(Ta, Tb, boundary, xp=xp, rows=rows, log=log)
    return o.real ** 2 + o.imag ** 2


def mps_svd_gram(F, chi, xp=np, log=None, sweep_back=True):
    """Unrounded Gram matrix of the rows of F by the gate-by-gate matrix product state at bond dimension chi.
    Returns (K, info) with the discarded weight (largest and mean over the rows)."""
    t0 = time.time()
    T, disc = mps_svd_states(F, chi, sweep_back=sweep_back)
    K = mps_gram(T, T, 'first', xp=xp, log=log)
    return K, {'mps_chi': int(chi), 'mps_discarded_weight_max': float(disc.max()), 'mps_discarded_weight_mean': float(disc.mean()),
               'mps_sec': round(time.time() - t0, 1), 'mps_max_abs_diag_minus_1': float(np.max(np.abs(np.diag(K) - 1.0)))}


def mpo_gram(F, xp=np, log=None):
    t0 = time.time()
    T = mpo_tensors(F)
    K = mps_gram(T, T, 'sum', xp=xp, log=log)
    return K, {'mpo_sec': round(time.time() - t0, 1), 'mpo_max_abs_diag_minus_1': float(np.max(np.abs(np.diag(K) - 1.0)))}


def get_xp(prefer_gpu=True):
    """cupy if a GPU is usable, else numpy."""
    if prefer_gpu:
        try:
            import cupy as cp
            cp.cuda.Device().mem_info
            return cp, 'cupy'
        except Exception:
            pass
    return np, 'numpy'


# ----------------------------------------------------------------------------- self-test on random angles
def stored_states(A):
    """State vectors by the stored code (qml_exact.kernels.Sim.bsp_reps, CPU), read only."""
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.dirname(os.path.dirname(here))
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from qml_exact import kernels
    sim = kernels.Sim(A.shape[1])
    return kernels.statevectors(sim, np.asarray(A, dtype=np.float64), 'bsp', 2), kernels


def selftest(qs, n_rows, gpu):
    rng = np.random.RandomState(0)
    xp, name = get_xp(gpu)
    print(f'selftest: random angles in [-1, 1], {n_rows} rows, backend {name}', flush=True)
    worst = {}
    for n in qs:
        A = rng.uniform(-1.0, 1.0, size=(n_rows, n))
        psi, kernels = stored_states(A)
        K_ref = kernels.gram_abs2(psi, psi)
        res = {}
        K4, i4 = mps_svd_gram(A, 4, xp=xp)
        K8, i8 = mps_svd_gram(A, 8, xp=xp)
        K2, i2 = mps_svd_gram(A, 2, xp=xp)
        Km, _ = mpo_gram(A, xp=xp)
        res['mps chi=4'] = float(np.abs(K4 - K_ref).max())
        res['mps chi=8'] = float(np.abs(K8 - K_ref).max())
        res['mps chi=2 (too small on purpose)'] = float(np.abs(K2 - K_ref).max())
        res['tensor network of the circuit'] = float(np.abs(Km - K_ref).max())
        Kc, _ = sv_gram_cpu(A, threads=4, mem_bytes=8e9)
        res['state vectors on CPUs'] = float(np.abs(Kc - K_ref).max())
        Kc2, _ = sv_gram_cpu(A, threads=2, mem_bytes=8e9, block=max(2, n_rows // 3))
        res['state vectors on CPUs, three blocks'] = float(np.abs(Kc2 - K_ref).max())
        if name == 'cupy':
            Ks, isv = sv_gram(A)
            res['state vectors on the GPU'] = float(np.abs(Ks - K_ref).max())
            Ks2, _ = sv_gram(A, block=max(2, n_rows // 3))
            res['state vectors on the GPU, three blocks'] = float(np.abs(Ks2 - K_ref).max())
        print(f'  q={n}: largest |difference| to the stored state-vector code: ' + '; '.join(f'{k} {v:.2e}' for k, v in res.items())
              + f' | discarded weight chi=4 {i4["mps_discarded_weight_max"]:.1e}, chi=8 {i8["mps_discarded_weight_max"]:.1e}, '
              f'chi=2 {i2["mps_discarded_weight_max"]:.1e}', flush=True)
        for k, v in res.items():
            if 'too small' not in k:
                worst[k] = max(worst.get(k, 0.0), v)
    ok = all(v <= 1e-10 for v in worst.values())
    print('selftest ' + ('passed' if ok else 'FAILED') + ': ' + '; '.join(f'{k} {v:.2e}' for k, v in worst.items()), flush=True)
    return ok


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--qs', default='2,3,4,5,7,9,12')
    ap.add_argument('--rows', type=int, default=24)
    ap.add_argument('--cpu', action='store_true')
    ap.add_argument('--bench', default=None, help='q:rows,... timing of the routines on random angles (no data)')
    ap.add_argument('--cpu_threads', type=int, default=0, help='bench: also time the CPU state vectors with this many threads')
    ap.add_argument('--cpu_mem_gb', type=float, default=32.0)
    a = ap.parse_args()
    if a.selftest:
        ok = selftest([int(x) for x in a.qs.split(',')], a.rows, not a.cpu)
        if not ok:
            sys.exit(1)
    if a.bench:
        rng = np.random.RandomState(1)
        xp, name = get_xp(not a.cpu)
        for item in a.bench.split(','):
            n, N = (int(x) for x in item.split(':'))
            A = rng.uniform(-1.0, 1.0, size=(N, n))
            Km, im = mpo_gram(A, xp=xp)
            K4, i4 = mps_svd_gram(A, 4, xp=xp)
            msg = (f'bench q={n} rows={N} backend {name}: tensor network {im["mpo_sec"]}s, gate-by-gate chi=4 {i4["mps_sec"]}s '
                   f'(discarded weight {i4["mps_discarded_weight_max"]:.1e}), largest |difference| between the two {np.abs(Km - K4).max():.2e}')
            if name == 'cupy':
                try:
                    Ks, isv = sv_gram(A, log=print)
                    msg += (f'; state vectors {isv["sv_sec"]}s (block {isv["sv_block_rows"]} rows, {isv["sv_states_generated"]} states generated, '
                            f'{isv["sv_gpu_total_gib"]} GiB GPU), largest |difference| to the tensor network {np.abs(Ks - Km).max():.2e}')
                except MemoryError as e:
                    msg += f'; state vectors not possible: {e}'
            if a.cpu_threads:
                Kc, ic = sv_gram_cpu(A, threads=a.cpu_threads, mem_bytes=a.cpu_mem_gb * 1e9, log=print)
                msg += (f'; state vectors on {a.cpu_threads} CPU threads {ic["sv_sec"]}s (block {ic["sv_block_rows"]} rows, '
                        f'{ic["sv_states_generated"]} states generated), largest |difference| to the tensor network {np.abs(Kc - Km).max():.2e}')
            print(msg, flush=True)
