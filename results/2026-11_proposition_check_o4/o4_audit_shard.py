#!/usr/bin/env python3
"""
o4_audit_shard.py -- results/2026-11_proposition_check_o4

Per-qubit-count shard runner for the O4 post hoc independent mathematical and
numerical audit of Proposition 1 (sections/07_scale.tex and sections/app_proof.tex).

Implements Tracks 0 to 4 from RUNBOOK.md:
  Track 0: Exact form cross-check (direct statevector, qml_exact.kernels.mps_kernel,
           50-digit mpmath, adjoint gradient vs finite differences, degenerate Q=0).
  Track 1: Six diverse random ensembles across ETA_IN (<= 1/4) and ETA_OUT (> 1/4).
  Track 2: Four active adversarial optimization families (A1 spectral Hessian,
           A2 exact O(q) adjoint L-BFGS-B, A3 batched projected Adam,
           A4 exact boundary-pinned eta = eta_cap) maximizing main_ratio and rel_ratio.
  Track 3: Direct corollary audit across C_GRID = [0.25, 0.5, 1, 2, 3, 4, 6, 8],
           both in-domain (q >= 16 c^2, including exact boundaries) and sub-threshold.
  Track 4: Breakdown transition summary for eta > 1/4 (min |f_d|, max |r_d|, poles).

Every winning adversarial pair is independently verified in 50-digit mpmath precision.
"""
import argparse
import importlib.util
import json
import math
import os
import socket
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import mpmath as mp
import numpy as np
import pandas as pd
from scipy.optimize import minimize

Q_GRID = [1, 2, 3, 4, 5, 6, 8, 12, 16, 20, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1152]
ETA_IN = [0.0625, 0.125, 0.1875, 0.25]
ETA_OUT = [0.26, 0.28, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.75, 1.00]
ETA_ALL = ETA_IN + ETA_OUT
C_GRID = [0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0]

W_FIRST = 1.25
W_BULK = 0.75
MAIN_BOUND = 5.0
REL_BOUND = 20.0 / 3.0


# ----------------------------------------------------------------------------- exact evaluators
def load_kernels_module(repo_root):
    """Load qml_exact/kernels.py directly via importlib (no __init__.py required)."""
    kpath = os.path.join(repo_root, "qml_exact", "kernels.py")
    spec = importlib.util.spec_from_file_location("qml_exact_kernels_standalone", kpath)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {kpath}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def direct_statevector_neg_ln_K(A, B):
    """Independent direct statevector evaluator for small q (q <= 12)."""
    M, q = A.shape
    D_dim = 1 << q
    idx = np.arange(D_dim, dtype=np.int64)
    bits = ((idx[:, None] >> (q - 1 - np.arange(q))[None, :]) & 1).astype(np.int64)
    src_bits = bits.copy()
    if q >= 2:
        src_bits[:, 1:] = bits[:, 1:] ^ bits[:, :-1]
    src = (src_bits * (1 << (q - 1 - np.arange(q)))[None, :]).sum(axis=1)
    bits_f = bits.astype(np.float64)

    def make_psi(X):
        half = 0.5 * X
        c, s = np.cos(half), np.sin(half)
        em, ep = np.exp(-1j * half), np.exp(1j * half)
        phi0 = (c * em - s * ep) / math.sqrt(2.0)
        phi1 = (s * em + c * ep) / math.sqrt(2.0)
        psi = np.ones((M, 1), dtype=np.complex128)
        for d in range(q):
            psi = (psi[:, :, None] * np.stack([phi0[:, d], phi1[:, d]], axis=1)[:, None, :]).reshape(M, -1)
        psi = psi[:, src]
        phase = np.exp(1j * (half @ bits_f.T * 2.0 - half.sum(axis=1, keepdims=True)))
        return psi * phase

    pa = make_psi(A)
    pb = make_psi(B)
    ov = np.einsum("ij,ij->i", pa.conj(), pb)
    K = np.abs(ov) ** 2
    with np.errstate(divide="ignore"):
        return -np.log(K), K


def neg_ln_K_normalized_batch(A, B):
    """Overflow- and pole-safe normalized (vp, vm) recurrence for -ln K_Q(A[i], B[i])."""
    M, q = A.shape
    t = 0.5 * (B - A)
    sig = 0.5 * (A + B)
    k_all = np.cos(t)
    s_all = np.sin(t)
    cs_all = np.cos(sig)
    ss_all = np.sin(sig)
    p_all = k_all * k_all - 1j * s_all * ss_all
    m_all = -cs_all * (ss_all + 1j * s_all)

    vp = np.ones(M, dtype=np.complex128)
    vm = np.ones(M, dtype=np.complex128)
    logn = np.zeros(M, dtype=np.float64)
    for d in range(q):
        k = k_all[:, d]
        s = s_all[:, d]
        p = p_all[:, d]
        m = m_all[:, d]
        np_ = k * p * vp - 1j * s * m * vm
        nm_ = -1j * s * p * vp + k * m * vm
        sc = np.abs(np_) + np.abs(nm_)
        sc[sc == 0.0] = 1.0
        vp = np_ / sc
        vm = nm_ / sc
        logn += np.log(sc)
    with np.errstate(divide="ignore"):
        return -2.0 * (logn + np.log(np.abs(vp)))


def eval_neg_ln_K_batch(A, B, chunk=2048):
    """Cancellation-free log1p evaluation of -ln K_Q(A[i], B[i]), plus min |f_d| and max |r_d|."""
    M, q = A.shape
    if M == 1:
        L, _, _, mf, mr, _ = neg_ln_K_and_grad_single(A[0], B[0], need_grad=False)
        return np.array([L]), np.array([mf]), np.array([mr])

    L_out = np.empty(M, dtype=np.float64)
    min_f_out = np.empty(M, dtype=np.float64)
    max_r_out = np.empty(M, dtype=np.float64)
    for st in range(0, M, chunk):
        en = min(st + chunk, M)
        Ac, Bc = A[st:en], B[st:en]
        mc = en - st
        t_all = 0.5 * (Bc - Ac)
        sig_all = 0.5 * (Ac + Bc)
        k_all = np.cos(t_all)
        s_all = np.sin(t_all)
        cs_all = np.cos(sig_all)
        ss_all = np.sin(sig_all)
        k2_all = k_all * k_all
        k3_all = k2_all * k_all
        p_all = k2_all - 1j * s_all * ss_all
        m_all = -cs_all * (ss_all + 1j * s_all)
        base_L = (-3.0 * np.log1p(-s_all * s_all)).sum(axis=1)

        r = np.ones(mc, dtype=np.complex128)
        L = base_L.copy()
        min_f = np.full(mc, np.inf, dtype=np.float64)
        max_r = np.zeros(mc, dtype=np.float64)
        with np.errstate(all="ignore"):
            for d in range(q):
                k = k_all[:, d]
                s = s_all[:, d]
                ss = ss_all[:, d]
                p = p_all[:, d]
                m = m_all[:, d]
                k3 = k3_all[:, d]
                z = (-1j * s / k3) * (k * ss + m * r)
                w = 2.0 * z.real + (z.real * z.real + z.imag * z.imag)
                f = k3 * (1.0 + z)
                af = np.abs(f)
                min_f = np.minimum(min_f, af)
                L -= np.log1p(w)
                r = (-1j * s * p + k * m * r) / f
                ar = np.abs(r)
                max_r = np.maximum(max_r, ar)
        bad = (min_f < 1e-9) | (~np.isfinite(L)) | (max_r > 1e6) | (~np.isfinite(max_r))
        if np.any(bad):
            L[bad] = neg_ln_K_normalized_batch(Ac[bad], Bc[bad])
        L_out[st:en] = L
        min_f_out[st:en] = min_f
        max_r_out[st:en] = max_r
    return L_out, min_f_out, max_r_out


def neg_ln_K_and_grad_single(a, b, need_grad=True):
    """Fast scalar pure-Python complex O(q) forward + adjoint pass for M == 1 (25x faster than M=1 NumPy)."""
    q = len(a)
    t_arr = 0.5 * (b - a)
    sig_arr = 0.5 * (a + b)
    ks = np.cos(t_arr).tolist()
    ss = np.sin(t_arr).tolist()
    cs_l = np.cos(sig_arr).tolist()
    ss_l = np.sin(sig_arr).tolist()

    r_in_l = [0j] * q
    z_l = [0j] * q
    f_l = [0j] * q
    r_out_l = [0j] * q
    p_l = [0j] * q
    m_l = [0j] * q
    w_l = [0.0] * q

    r = 1.0 + 0.0j
    L = 0.0
    min_f = math.inf
    max_r = 0.0
    valid = True

    for d in range(q):
        k = ks[d]
        s = ss[d]
        c = cs_l[d]
        sn = ss_l[d]
        k2 = k * k
        k3 = k2 * k
        p = complex(k2, -s * sn)
        m = complex(-c * sn, -c * s)
        u = k * sn + m * r
        z = complex(0.0, -s / k3) * u
        zr, zi = z.real, z.imag
        w = 2.0 * zr + (zr * zr + zi * zi)
        f = k3 * (1.0 + z)
        af = abs(f)
        if af < min_f:
            min_f = af
        if af < 1e-10 or (1.0 + w) <= 1e-15 or (1.0 - s * s) <= 1e-15:
            valid = False
            break
        L += -3.0 * math.log1p(-s * s) - math.log1p(w)
        r_next = (complex(0.0, -s) * p + k * m * r) / f
        ar = abs(r_next)
        if ar > max_r:
            max_r = ar
        if ar > 1e7 or not math.isfinite(ar):
            valid = False
            break
        r_in_l[d] = r
        z_l[d] = z
        f_l[d] = f
        r_out_l[d] = r_next
        p_l[d] = p
        m_l[d] = m
        w_l[d] = w
        r = r_next

    if not valid or not math.isfinite(L):
        L = float(neg_ln_K_normalized_batch(a[None, :], b[None, :])[0])
        return L, np.zeros(q, dtype=np.float64), np.zeros(q, dtype=np.float64), min_f, max_r, False

    if not need_grad:
        return L, None, None, min_f, max_r, True

    gA = [0.0] * q
    gB = [0.0] * q
    r_bar = 0.0 + 0.0j
    for d in range(q - 1, -1, -1):
        r_in = r_in_l[d]
        z = z_l[d]
        f = f_l[d]
        r_out = r_out_l[d]
        p = p_l[d]
        m = m_l[d]
        k = ks[d]
        s = ss[d]
        c = cs_l[d]
        sn = ss_l[d]
        w = w_l[d]
        k2 = k * k
        k3 = k2 * k

        N_bar = r_bar / f.conjugate()
        f_bar = -(r_out / f).conjugate() * r_bar

        w_bar = -1.0 / (1.0 + w)
        z_bar = 2.0 * w_bar * (1.0 + z) + k3 * f_bar
        k_bar = (f_bar.conjugate() * (3.0 * k2 * (1.0 + z))).real

        u = k * sn + m * r_in
        u_bar = complex(0.0, s / k3) * z_bar
        z_bc = z_bar.conjugate()
        s_bar = (z_bc * (complex(0.0, -1.0 / k3) * u)).real
        k_bar += (z_bc * (-3.0 * z / k)).real

        u_bc = u_bar.conjugate()
        k_bar += (u_bc * sn).real
        sn_bar = (u_bc * k).real
        m_bar = r_in.conjugate() * u_bar
        r_in_bar = m.conjugate() * u_bar

        N_bc = N_bar.conjugate()
        s_bar += (N_bc * (complex(0.0, -1.0) * p)).real
        p_bar = complex(0.0, s) * N_bar
        k_bar += (N_bc * (m * r_in)).real
        m_bar += (k * r_in).conjugate() * N_bar
        r_in_bar += (k * m).conjugate() * N_bar

        p_bc = p_bar.conjugate()
        k_bar += (p_bc * (2.0 * k)).real
        s_bar += (p_bc * complex(0.0, -sn)).real
        sn_bar += (p_bc * complex(0.0, -s)).real

        m_bc = m_bar.conjugate()
        c_bar = (m_bc * complex(-sn, -s)).real
        sn_bar += (m_bc * (-c)).real
        s_bar += (m_bc * complex(0.0, -c)).real

        t_bar = 6.0 * (s / k) + s_bar * k - k_bar * s
        sig_bar = sn_bar * c - c_bar * sn
        gA[d] = 0.5 * (sig_bar - t_bar)
        gB[d] = 0.5 * (sig_bar + t_bar)
        r_bar = r_in_bar

    gA_arr = np.array(gA, dtype=np.float64)
    gB_arr = np.array(gB, dtype=np.float64)
    if not (np.all(np.isfinite(gA_arr)) and np.all(np.isfinite(gB_arr))):
        return L, np.zeros(q, dtype=np.float64), np.zeros(q, dtype=np.float64), min_f, max_r, False
    return L, gA_arr, gB_arr, min_f, max_r, True


def quadratic_and_cubic(A, B):
    """Return Q, n2 = ||Delta||_2^2, Q3, and per-pair eta_pair for row pairs (A[i], B[i])."""
    D = B - A
    S = 0.5 * (A + B)
    D2 = D * D
    n2 = D2.sum(axis=1)
    Q = W_BULK * n2 + (W_FIRST - W_BULK) * D2[:, 0]
    cubic = np.zeros_like(n2)
    q = A.shape[1]
    if q >= 2:
        cubic -= S[:, 1] * D[:, 0] * D[:, 1] + 0.5 * S[:, 0] * D2[:, 1]
    if q >= 3:
        cubic -= 0.5 * (S[:, 2:] * D[:, 2:] * D[:, 1:-1]).sum(axis=1)
    eta_pair = np.maximum(np.abs(A).max(axis=1), np.abs(B).max(axis=1))
    return Q, n2, Q + cubic, eta_pair


def neg_ln_K_and_grad_batch(A, B):
    """Exact O(q) forward + reverse-mode complex adjoint gradient of L = -ln K_Q(A, B)."""
    M, q = A.shape
    if M == 1:
        L, gA, gB, mf, mr, v = neg_ln_K_and_grad_single(A[0], B[0], need_grad=True)
        return (
            np.array([L]),
            gA[None, :],
            gB[None, :],
            np.array([mf]),
            np.array([mr]),
            np.array([v]),
        )

    t_all = 0.5 * (B - A)
    sig_all = 0.5 * (A + B)
    k_all = np.cos(t_all)
    s_all = np.sin(t_all)
    cs_all = np.cos(sig_all)
    ss_all = np.sin(sig_all)
    k2_all = k_all * k_all
    k3_all = k2_all * k_all
    p_all = k2_all - 1j * s_all * ss_all
    m_all = -cs_all * (ss_all + 1j * s_all)

    r_in_arr = np.empty((q, M), dtype=np.complex128)
    z_arr = np.empty((q, M), dtype=np.complex128)
    f_arr = np.empty((q, M), dtype=np.complex128)
    r_out_arr = np.empty((q, M), dtype=np.complex128)
    w_arr = np.empty((q, M), dtype=np.float64)

    r = np.ones(M, dtype=np.complex128)
    L = (-3.0 * np.log1p(-s_all * s_all)).sum(axis=1)
    min_f = np.full(M, np.inf, dtype=np.float64)
    max_r = np.zeros(M, dtype=np.float64)

    with np.errstate(all="ignore"):
        for d in range(q):
            k = k_all[:, d]
            s = s_all[:, d]
            ss = ss_all[:, d]
            p = p_all[:, d]
            m = m_all[:, d]
            k3 = k3_all[:, d]
            u = k * ss + m * r
            z = (-1j * s / k3) * u
            w = 2.0 * z.real + (z.real * z.real + z.imag * z.imag)
            f = k3 * (1.0 + z)
            N = -1j * s * p + k * m * r
            r_next = N / f

            L -= np.log1p(w)
            min_f = np.minimum(min_f, np.abs(f))
            max_r = np.maximum(max_r, np.abs(r_next))

            r_in_arr[d] = r
            z_arr[d] = z
            f_arr[d] = f
            r_out_arr[d] = r_next
            w_arr[d] = w
            r = r_next

        valid = (min_f >= 1e-10) & np.isfinite(L) & (max_r <= 1e7) & np.isfinite(max_r)
        if np.any(~valid):
            L[~valid] = neg_ln_K_normalized_batch(A[~valid], B[~valid])

        gA = np.zeros((M, q), dtype=np.float64)
        gB = np.zeros((M, q), dtype=np.float64)
        r_bar = np.zeros(M, dtype=np.complex128)

        for d in range(q - 1, -1, -1):
            r_in = r_in_arr[d]
            z = z_arr[d]
            f = f_arr[d]
            r_out = r_out_arr[d]
            w = w_arr[d]
            k = k_all[:, d]
            s = s_all[:, d]
            cs = cs_all[:, d]
            ss = ss_all[:, d]
            p = p_all[:, d]
            m = m_all[:, d]
            k2 = k2_all[:, d]
            k3 = k3_all[:, d]

            N_bar = r_bar / f.conj()
            f_bar = -(r_out / f).conj() * r_bar

            w_bar = -1.0 / (1.0 + w)
            z_bar = 2.0 * w_bar * (1.0 + z) + k3 * f_bar
            k_bar = (f_bar.conj() * (3.0 * k2 * (1.0 + z))).real

            u = k * ss + m * r_in
            u_bar = (1j * s / k3) * z_bar
            s_bar = (z_bar.conj() * (-1j * u / k3)).real
            k_bar += (z_bar.conj() * (-3.0 * z / k)).real

            k_bar += (u_bar.conj() * ss).real
            ss_bar = (u_bar.conj() * k).real
            m_bar = r_in.conj() * u_bar
            r_in_bar = m.conj() * u_bar

            s_bar += (N_bar.conj() * (-1j * p)).real
            p_bar = (1j * s) * N_bar
            k_bar += (N_bar.conj() * (m * r_in)).real
            m_bar += (k * r_in).conj() * N_bar
            r_in_bar += (k * m).conj() * N_bar

            k_bar += (p_bar.conj() * (2.0 * k)).real
            s_bar += (p_bar.conj() * (-1j * ss)).real
            ss_bar += (p_bar.conj() * (-1j * s)).real

            cs_bar = (m_bar.conj() * (-(ss + 1j * s))).real
            ss_bar += (m_bar.conj() * (-cs)).real
            s_bar += (m_bar.conj() * (-1j * cs)).real

            t_bar = 6.0 * (s / k) + s_bar * k - k_bar * s
            sig_bar = ss_bar * cs - cs_bar * ss

            gA[:, d] = 0.5 * (sig_bar - t_bar)
            gB[:, d] = 0.5 * (sig_bar + t_bar)
            r_bar = r_in_bar

        bad_g = (~valid) | (~np.all(np.isfinite(gA), axis=1)) | (~np.all(np.isfinite(gB), axis=1))
        if np.any(bad_g):
            gA[bad_g] = 0.0
            gB[bad_g] = 0.0
            valid[bad_g] = False

    return L, gA, gB, min_f, max_r, valid


def eval_pair_mp50(a, b, dps=50):
    """Independent 50-digit arbitrary-precision evaluation of a single angle pair (a, b)."""
    with mp.workdps(dps):
        q = len(a)
        vp = mp.mpc(1, 0)
        vm = mp.mpc(1, 0)
        logn = mp.mpf(0)
        n2 = mp.mpf(0)
        Q = mp.mpf(0)
        eta_pair = mp.mpf(0)
        min_abs_f = mp.mpf("inf")
        max_abs_r = mp.mpf(0)
        r = mp.mpc(1, 0)
        r_valid = True
        for d in range(q):
            ad = mp.mpf(float(a[d]))
            bd = mp.mpf(float(b[d]))
            ad_abs = abs(ad)
            bd_abs = abs(bd)
            if ad_abs > eta_pair:
                eta_pair = ad_abs
            if bd_abs > eta_pair:
                eta_pair = bd_abs
            D = bd - ad
            S = (ad + bd) / 2
            D2 = D * D
            n2 += D2
            Q += (mp.mpf(5) / 4 if d == 0 else mp.mpf(3) / 4) * D2
            t = D / 2
            k = mp.cos(t)
            s = mp.sin(t)
            cs = mp.cos(S)
            ss = mp.sin(S)
            p = k * k - mp.mpc(0, 1) * s * ss
            m = -cs * (ss + mp.mpc(0, 1) * s)
            np_ = k * p * vp - mp.mpc(0, 1) * s * m * vm
            nm_ = -mp.mpc(0, 1) * s * p * vp + k * m * vm
            sc = abs(np_) + abs(nm_)
            if sc == 0:
                sc = mp.mpf(1)
            vp = np_ / sc
            vm = nm_ / sc
            logn += mp.log(sc)
            if r_valid:
                f_d = k * p - mp.mpc(0, 1) * s * m * r
                af = abs(f_d)
                if af < min_abs_f:
                    min_abs_f = af
                if af > mp.mpf("1e-40"):
                    r = (-mp.mpc(0, 1) * s * p + k * m * r) / f_d
                    ar = abs(r)
                    if ar > max_abs_r:
                        max_abs_r = ar
                else:
                    r_valid = False
                    max_abs_r = mp.mpf("inf")
        avp = abs(vp)
        if avp == 0:
            L = mp.mpf("inf")
            K = mp.mpf(0)
        else:
            lnK = 2 * (logn + mp.log(avp))
            L = -lnK
            K = mp.exp(lnK)
        R = L - Q
        if n2 > 0 and eta_pair > 0 and mp.isfinite(L):
            main_ratio = abs(R) / (eta_pair * n2)
            rel_ratio = abs(R) / (Q * eta_pair)
            rel_err = abs(R) / Q
        elif not mp.isfinite(L):
            main_ratio = mp.mpf("inf")
            rel_ratio = mp.mpf("inf")
            rel_err = mp.mpf("inf")
        else:
            main_ratio = mp.mpf(0)
            rel_ratio = mp.mpf(0)
            rel_err = mp.mpf(0)
        return {
            "neg_ln_K_mp50": float(L),
            "K_mp50": float(K),
            "Q_mp50": float(Q),
            "n2_mp50": float(n2),
            "eta_pair_mp50": float(eta_pair),
            "R_signed_mp50": float(R),
            "main_ratio_mp50": float(main_ratio),
            "rel_ratio_mp50": float(rel_ratio),
            "rel_err_mp50": float(rel_err),
            "min_abs_f_mp50": float(min_abs_f),
            "max_abs_r_mp50": float(max_abs_r),
        }


# ----------------------------------------------------------------------------- Track 0: exact verify
def run_track0(q, repo_root, rng, smoke):
    rows = []
    if q <= 12:
        n_pairs = 16 if smoke else 64
        for eta in [0.25, 0.5, 1.0]:
            A = rng.uniform(-eta, eta, size=(n_pairs, q))
            B = rng.uniform(-eta, eta, size=(n_pairs, q))
            L_sv, K_sv = direct_statevector_neg_ln_K(A, B)
            L_c, _, _ = eval_neg_ln_K_batch(A, B)
            K_c = np.exp(-L_c)
            ok = K_sv > 1e-250
            dK = float(np.abs(K_c - K_sv).max())
            dL = float(np.abs(L_c[ok] - L_sv[ok]).max()) if ok.any() else 0.0
            rows.append(
                dict(
                    q=q,
                    reference="direct_statevector",
                    regime=f"eta={eta}",
                    n_pairs=n_pairs,
                    max_abs_dK=dK,
                    max_abs_dlnK=dL,
                    passed=bool(dK <= 1e-11 and dL <= 1e-11),
                )
            )
    if q >= 2:
        k_mod = load_kernels_module(repo_root)
        n_rows = 8 if smoke else 16
        betas = [("0.25", 0.25), ("rule", min(1.0, 4.0 / math.sqrt(q))), ("1.0", 1.0)]
        for label, beta in betas:
            A = beta * rng.uniform(-1.0, 1.0, size=(n_rows, q))
            B = beta * rng.uniform(-1.0, 1.0, size=(n_rows, q))
            Kt = k_mod.mps_kernel(A, B, round8=False)
            A_rep = np.repeat(A, n_rows, axis=0)
            B_rep = np.tile(B, (n_rows, 1))
            L_c, _, _ = eval_neg_ln_K_batch(A_rep, B_rep)
            L_c = L_c.reshape(n_rows, n_rows)
            K_c = np.exp(-L_c)
            ok = Kt > 1e-250
            dK = float(np.abs(K_c - Kt).max())
            dL = float(np.abs(-L_c[ok] - np.log(Kt[ok])).max()) if ok.any() else 0.0
            rows.append(
                dict(
                    q=q,
                    reference="qml_exact_mps",
                    regime=f"beta={label}",
                    n_pairs=n_rows * n_rows,
                    max_abs_dK=dK,
                    max_abs_dlnK=dL,
                    passed=bool(dK <= 1e-11 and dL <= 1e-11),
                )
            )
    n_mp = 6 if smoke else 16
    for label, eta, delta_scale in [
        ("eta=0.25_full", 0.25, None),
        ("eta=0.25_smallD1e-5", 0.25, 1e-5),
        ("eta=0.5_full", 0.5, None),
    ]:
        if delta_scale is None:
            A = rng.uniform(-eta, eta, size=(n_mp, q))
            B = rng.uniform(-eta, eta, size=(n_mp, q))
        else:
            S = rng.uniform(-eta + delta_scale, eta - delta_scale, size=(n_mp, q))
            dvec = rng.normal(size=(n_mp, q))
            dvec /= np.linalg.norm(dvec, axis=1, keepdims=True)
            dvec *= delta_scale
            A = np.clip(S - 0.5 * dvec, -eta, eta)
            B = np.clip(S + 0.5 * dvec, -eta, eta)
        L_c, _, _ = eval_neg_ln_K_batch(A, B)
        Q_c, n2_c, _, ep_c = quadratic_and_cubic(A, B)
        max_dL = 0.0
        max_drat = 0.0
        for i in range(n_mp):
            mp_res = eval_pair_mp50(A[i], B[i], dps=50)
            max_dL = max(max_dL, abs(L_c[i] - mp_res["neg_ln_K_mp50"]))
            rat_c = abs(L_c[i] - Q_c[i]) / (ep_c[i] * n2_c[i])
            max_drat = max(max_drat, abs(rat_c - mp_res["main_ratio_mp50"]))
        rows.append(
            dict(
                q=q,
                reference="mpmath_50dps",
                regime=label,
                n_pairs=n_mp,
                max_abs_dK=max_drat,
                max_abs_dlnK=max_dL,
                passed=bool(max_dL <= 1e-11 and max_drat <= 1e-8),
            )
        )
    # Adjoint gradient check (both batch M=3 and single M=1 fast path!)
    A_g = rng.uniform(-0.25, 0.25, size=(3, q))
    B_g = rng.uniform(-0.25, 0.25, size=(3, q))
    L_b, gA, gB, _, _, valid = neg_ln_K_and_grad_batch(A_g, B_g)
    L_s0, gA_s0, gB_s0, _, _, v_s0 = neg_ln_K_and_grad_single(A_g[0], B_g[0], need_grad=True)
    single_vs_batch = max(
        abs(L_s0 - L_b[0]),
        float(np.abs(gA_s0 - gA[0]).max()),
        float(np.abs(gB_s0 - gB[0]).max()),
    )
    coords = list(range(min(q, 4))) + ([q - 1] if q > 4 else [])
    if q > 8:
        coords = sorted(set(coords + [q // 2]))
    h_mp = mp.mpf("1e-12")
    max_gerr = single_vs_batch
    a0_vec = A_g[0].copy()
    b0_vec = B_g[0].copy()
    for d in coords:
        with mp.workdps(50):
            def eval_L_mp(av, bv):
                v0 = mp.mpc(1, 0); v1 = mp.mpc(1, 0); ln_s = mp.mpf(0)
                for ii in range(q):
                    D = bv[ii] - av[ii]; S = (av[ii] + bv[ii]) / 2
                    kk = mp.cos(D / 2); ss = mp.sin(D / 2)
                    pp = kk * kk - mp.mpc(0, 1) * ss * mp.sin(S)
                    mm = -mp.cos(S) * (mp.sin(S) + mp.mpc(0, 1) * ss)
                    n0 = kk * pp * v0 - mp.mpc(0, 1) * ss * mm * v1
                    n1 = -mp.mpc(0, 1) * ss * pp * v0 + kk * mm * v1
                    sc = abs(n0) + abs(n1)
                    v0 = n0 / sc; v1 = n1 / sc; ln_s += mp.log(sc)
                return -2 * (ln_s + mp.log(abs(v0)))
            av_m = [mp.mpf(float(x)) for x in a0_vec]
            bv_m = [mp.mpf(float(x)) for x in b0_vec]
            av_p = list(av_m); av_p[d] += h_mp
            av_n = list(av_m); av_n[d] -= h_mp
            fdA = float((eval_L_mp(av_p, bv_m) - eval_L_mp(av_n, bv_m)) / (2 * h_mp))
            bv_p = list(bv_m); bv_p[d] += h_mp
            bv_n = list(bv_m); bv_n[d] -= h_mp
            fdB = float((eval_L_mp(av_m, bv_p) - eval_L_mp(av_m, bv_n)) / (2 * h_mp))
        max_gerr = max(max_gerr, abs(fdA - gA[0, d]), abs(fdB - gB[0, d]))
    rows.append(
        dict(
            q=q,
            reference="adjoint_grad_fd",
            regime="eta=0.25_mp50_fd",
            n_pairs=len(coords),
            max_abs_dK=max_gerr,
            max_abs_dlnK=single_vs_batch,
            passed=bool(np.all(valid) and v_s0 and max_gerr <= 1e-11),
        )
    )
    A0 = rng.uniform(-0.25, 0.25, size=(8, q))
    L_eq, _, _ = eval_neg_ln_K_batch(A0, A0)
    Z0 = np.zeros((4, q))
    L_z, _, _ = eval_neg_ln_K_batch(Z0, Z0)
    deg_err = float(max(np.abs(L_eq).max(), np.abs(L_z).max()))
    rows.append(
        dict(
            q=q,
            reference="degenerate_Q0",
            regime="u_eq_uprime_and_beta0",
            n_pairs=12,
            max_abs_dK=deg_err,
            max_abs_dlnK=deg_err,
            passed=bool(deg_err <= 1e-15),
        )
    )
    return rows


# ----------------------------------------------------------------------------- ensemble generator
def sample_ensemble(name, q, eta_cap, N, rng):
    """Generate (A, B) angle pairs of shape (M, q) inside [-eta_cap, eta_cap]^q."""
    if name == "E1_uniform_interior":
        A = rng.uniform(-eta_cap, eta_cap, size=(N, q))
        B = rng.uniform(-eta_cap, eta_cap, size=(N, q))
    elif name == "E2_boundary_pushed":
        A = rng.uniform(-1.0, 1.0, size=(N, q))
        B = rng.uniform(-1.0, 1.0, size=(N, q))
        mx = np.maximum(np.abs(A).max(axis=1), np.abs(B).max(axis=1))
        mx[mx == 0.0] = 1.0
        sc = eta_cap / mx[:, None]
        A *= sc
        B *= sc
    elif name == "E3_corners":
        if q <= 6:
            corners = np.array(np.meshgrid(*[[-1.0, 1.0]] * q)).reshape(q, -1).T
            nc = len(corners)
            ia, ib = np.meshgrid(np.arange(nc), np.arange(nc))
            keep = ia.ravel() != ib.ravel()
            A = eta_cap * corners[ia.ravel()[keep]]
            B = eta_cap * corners[ib.ravel()[keep]]
        else:
            A = eta_cap * rng.choice([-1.0, 1.0], size=(N, q))
            B = eta_cap * rng.choice([-1.0, 1.0], size=(N, q))
            same = np.all(A == B, axis=1)
            if np.any(same):
                B[same, 0] *= -1.0
    elif name == "E4_bimodal_beta":
        uA = 2.0 * rng.beta(0.2, 0.2, size=(N, q)) - 1.0
        uB = 2.0 * rng.beta(0.2, 0.2, size=(N, q)) - 1.0
        A = eta_cap * uA
        B = eta_cap * uB
    elif name == "E5_localized_sparse":
        A = eta_cap * rng.choice([-1.0, 1.0], size=(N, q))
        B = A.copy()
        k_choices = [k for k in (1, 2, 3, 4, 6, 8) if k <= q]
        k_arr = rng.choice(k_choices, size=N)
        half = N // 2
        lead_lim = min(8, q)
        for i in range(half):
            k = int(k_arr[i])
            idx = rng.choice(lead_lim, size=k, replace=False) if k <= lead_lim else rng.choice(q, size=k, replace=False)
            if i % 2 == 0:
                A[i, idx] = rng.uniform(-eta_cap, eta_cap, size=k)
                B[i, idx] = rng.uniform(-eta_cap, eta_cap, size=k)
            else:
                sgn = np.sign(A[i, idx])
                dmag = rng.uniform(1e-4, 0.2 * eta_cap, size=k)
                A[i, idx] = sgn * eta_cap
                B[i, idx] = sgn * (eta_cap - dmag)
        for i in range(half, N):
            k = int(k_arr[i])
            idx = rng.choice(q, size=k, replace=False)
            A[i, idx] = rng.uniform(-eta_cap, eta_cap, size=k)
            B[i, idx] = rng.uniform(-eta_cap, eta_cap, size=k)
    elif name == "E6_small_delta_boundary":
        S = np.empty((N, q), dtype=np.float64)
        n1 = N // 4
        n2 = N // 2
        n3 = (3 * N) // 4
        S[:n1] = eta_cap
        S[n1:n2] = -eta_cap
        alt = np.where((np.arange(q) % 2) == 0, eta_cap, -eta_cap)
        S[n2:n3] = alt[None, :]
        S[n3:] = eta_cap * rng.choice([-1.0, 1.0], size=(N - n3, q))
        dvec = rng.normal(size=(N, q))
        if q > 12:
            dvec[::2, 12:] = 0.0
        norms = np.linalg.norm(dvec, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        dvec /= norms
        scales = 10.0 ** rng.uniform(-4.0, -2.0, size=(N, 1))
        scales = np.minimum(scales, 0.5 * eta_cap)
        D = dvec * scales
        S_adj = np.sign(S) * np.maximum(0.0, eta_cap - 0.5 * np.abs(D))
        A = np.clip(S_adj - 0.5 * D, -eta_cap, eta_cap)
        B = np.clip(S_adj + 0.5 * D, -eta_cap, eta_cap)
    else:
        raise ValueError(f"Unknown ensemble {name}")
    return A, B


# ----------------------------------------------------------------------------- Track 1: random stress
def run_track1(q, rng, smoke):
    if smoke:
        N = 400
    elif q <= 64:
        N = 20000
    elif q <= 256:
        N = 10000
    else:
        N = 5000

    ensembles = [
        "E1_uniform_interior",
        "E2_boundary_pushed",
        "E3_corners",
        "E4_bimodal_beta",
        "E5_localized_sparse",
        "E6_small_delta_boundary",
    ]
    rows = []
    seed_pool = {}

    for eta_cap in ETA_ALL:
        seed_pool[(eta_cap, "main_ratio")] = []
        seed_pool[(eta_cap, "rel_ratio")] = []
        for ename in ensembles:
            A, B = sample_ensemble(ename, q, eta_cap, N, rng)
            L, min_f, max_r = eval_neg_ln_K_batch(A, B)
            Q, n2, Q3, ep = quadratic_and_cubic(A, B)
            ok = (n2 > 1e-20) & (ep > 1e-20)
            if not np.any(ok):
                continue
            L, min_f, max_r = L[ok], min_f[ok], max_r[ok]
            Q, n2, Q3, ep = Q[ok], n2[ok], Q3[ok], ep[ok]
            A, B = A[ok], B[ok]

            R = L - Q
            with np.errstate(divide="ignore", invalid="ignore"):
                main_r = np.abs(R) / (ep * n2)
                rel_r = np.abs(R) / (Q * ep)
                cub_r = np.abs(L - Q3) / (ep * ep * n2)
            main_r = np.where(np.isnan(main_r), 0.0, main_r)
            rel_r = np.where(np.isnan(rel_r), 0.0, rel_r)
            cub_r = np.where(np.isnan(cub_r), 0.0, cub_r)

            i_main = int(np.argmax(main_r))
            i_rel = int(np.argmax(rel_r))
            seed_pool[(eta_cap, "main_ratio")].append((float(main_r[i_main]), A[i_main].copy(), B[i_main].copy()))
            seed_pool[(eta_cap, "rel_ratio")].append((float(rel_r[i_rel]), A[i_rel].copy(), B[i_rel].copy()))

            finite_m = np.isfinite(main_r)
            rows.append(
                dict(
                    q=q,
                    eta_cap=eta_cap,
                    in_domain=bool(eta_cap <= 0.25 + 1e-12),
                    ensemble=ename,
                    n_pairs=int(len(L)),
                    max_main_ratio=float(main_r[i_main]),
                    mean_main_ratio=float(main_r[finite_m].mean()) if finite_m.any() else float("inf"),
                    max_rel_ratio=float(rel_r[i_rel]),
                    mean_rel_ratio=float(rel_r[finite_m].mean()) if finite_m.any() else float("inf"),
                    max_cubic_ratio=float(np.max(cub_r)),
                    min_abs_f=float(np.min(min_f)),
                    max_abs_r=float(np.max(max_r)),
                    min_K_Q=float(np.exp(-np.max(L))) if np.isfinite(np.max(L)) else 0.0,
                    n_violations_main=int(np.sum(main_r > MAIN_BOUND)),
                    n_violations_rel=int(np.sum(rel_r > REL_BOUND)),
                )
            )
    return rows, seed_pool


# ----------------------------------------------------------------------------- Track 2: adversarial opt
def _hessian_vec_prod_batched(S_mat, V_mat, h=1e-5):
    """Batched exact matrix-free G(S[i]) V[i] for P patterns simultaneously."""
    P, q = S_mat.shape
    nv = np.linalg.norm(V_mat, axis=1, keepdims=True)
    safe = nv > 1e-15
    Vn = np.where(safe, V_mat / np.where(safe, nv, 1.0), 0.0)
    A = np.concatenate([S_mat - 0.5 * h * Vn, S_mat + 0.5 * h * Vn], axis=0)
    B = np.concatenate([S_mat + 0.5 * h * Vn, S_mat - 0.5 * h * Vn], axis=0)
    _, gA, gB, _, _, valid = neg_ln_K_and_grad_batch(A, B)
    gD_p = 0.5 * (gB[:P] - gA[:P])
    gD_m = 0.5 * (gB[P:] - gA[P:])
    ok = valid[:P] & valid[P:] & safe[:, 0]
    out = nv * (gD_p - gD_m) / (4.0 * h)
    out[~ok] = 0.0
    return out


def _eval_spectral_attack(q, eta_cap, rng, smoke):
    """A1_spectral_hessian: exact local metric deviation G(S) - G_0 across boundary sign patterns."""
    patterns = [np.ones(q), -np.ones(q)]
    if q >= 2:
        alt = np.where((np.arange(q) % 2) == 0, 1.0, -1.0)
        patterns.append(alt)
        patterns.append(-alt)
        for k in (1, 2, 3, 4):
            if k < q:
                p = np.ones(q)
                p[:k] = -1.0
                patterns.append(p)
                patterns.append(-p)
        n_rand = 4 if smoke else 10
        for _ in range(n_rand):
            patterns.append(rng.choice([-1.0, 1.0], size=q))

    P = len(patterns)
    pat_mat = np.stack(patterns, axis=0)
    S_mat = pat_mat * eta_cap
    g0_diag = np.full(q, W_BULK, dtype=np.float64)
    g0_diag[0] = W_FIRST
    inv_sqrt_g0 = 1.0 / np.sqrt(g0_diag)

    cand_main_list = []
    cand_rel_list = []

    if q <= 48:
        h = 1e-5
        I_q = np.eye(q, dtype=np.float64)
        for idx_p in range(P):
            S_base = S_mat[idx_p]
            A_b = np.concatenate([S_base[None, :] - 0.5 * h * I_q, S_base[None, :] + 0.5 * h * I_q], axis=0)
            B_b = np.concatenate([S_base[None, :] + 0.5 * h * I_q, S_base[None, :] - 0.5 * h * I_q], axis=0)
            _, gA, gB, _, _, valid = neg_ln_K_and_grad_batch(A_b, B_b)
            if not np.all(valid):
                continue
            G = (0.5 * (gB[:q] - gA[:q]) - 0.5 * (gB[q:] - gA[q:])) / (4.0 * h)
            G = 0.5 * (G + G.T)
            M_main = G - np.diag(g0_diag)
            M_rel = (inv_sqrt_g0[:, None] * M_main) * inv_sqrt_g0[None, :]
            _, Vm = np.linalg.eigh(M_main)
            _, Vr = np.linalg.eigh(M_rel)
            cand_main_list.append((pat_mat[idx_p], Vm[:, -1]))
            cand_main_list.append((pat_mat[idx_p], Vm[:, 0]))
            cand_rel_list.append((pat_mat[idx_p], inv_sqrt_g0 * Vr[:, -1]))
            cand_rel_list.append((pat_mat[idx_p], inv_sqrt_g0 * Vr[:, 0]))
    else:
        # Batched Lanczos across all P sign patterns simultaneously!
        steps = 8 if smoke else 16

        def batched_lanczos(mode, v0_vec, n_steps):
            V_hist = np.zeros((n_steps, P, q), dtype=np.float64)
            alphas = np.zeros((P, n_steps), dtype=np.float64)
            betas = np.zeros((P, n_steps - 1), dtype=np.float64)
            v0_n = v0_vec / np.linalg.norm(v0_vec)
            V_cur = np.broadcast_to(v0_n[None, :], (P, q)).copy()
            V_prev = np.zeros((P, q), dtype=np.float64)
            beta_prev = np.zeros(P, dtype=np.float64)
            for j in range(n_steps):
                V_hist[j] = V_cur
                if mode == "main":
                    W = _hessian_vec_prod_batched(S_mat, V_cur) - V_cur * g0_diag[None, :]
                else:
                    U = V_cur * inv_sqrt_g0[None, :]
                    W = (_hessian_vec_prod_batched(S_mat, U) - U * g0_diag[None, :]) * inv_sqrt_g0[None, :]
                W -= beta_prev[:, None] * V_prev
                al = (V_cur * W).sum(axis=1)
                W -= al[:, None] * V_cur
                # Re-orthogonalize against previous basis vectors
                for prev_j in range(j):
                    proj = (V_hist[prev_j] * W).sum(axis=1)
                    W -= proj[:, None] * V_hist[prev_j]
                alphas[:, j] = al
                if j < n_steps - 1:
                    bn = np.linalg.norm(W, axis=1)
                    betas[:, j] = bn
                    V_prev = V_cur
                    V_cur = np.where((bn > 1e-12)[:, None], W / np.where(bn > 1e-12, bn, 1.0)[:, None], 0.0)
                    beta_prev = np.where(bn > 1e-12, bn, 0.0)
            out_vecs = []
            for p_i in range(P):
                T = np.diag(alphas[p_i]) + np.diag(betas[p_i], 1) + np.diag(betas[p_i], -1)
                _, Y = np.linalg.eigh(T)
                vmax = Y[:, -1] @ V_hist[:, p_i, :]
                vmin = Y[:, 0] @ V_hist[:, p_i, :]
                if mode == "rel":
                    vmax = inv_sqrt_g0 * vmax
                    vmin = inv_sqrt_g0 * vmin
                out_vecs.append((pat_mat[p_i], vmax))
                out_vecs.append((pat_mat[p_i], vmin))
            return out_vecs

        v_loc = np.zeros(q, dtype=np.float64)
        v_loc[: min(12, q)] = 0.35 ** np.arange(min(12, q))
        v_uni = np.ones(q, dtype=np.float64)
        cand_main_list = batched_lanczos("main", v_loc, steps) + batched_lanczos("main", v_uni, min(8, steps))
        cand_rel_list = batched_lanczos("rel", v_loc, steps)

    def eval_cands(clist, obj):
        if not clist:
            return (-1.0, None, None), []
        h_eps = 1e-4
        As, Bs = [], []
        for pat, v in clist:
            nv = np.linalg.norm(v)
            if nv < 1e-14:
                continue
            D = (h_eps / nv) * v
            S_adj = pat * np.maximum(0.0, eta_cap - 0.5 * np.abs(D))
            As.append(np.clip(S_adj - 0.5 * D, -eta_cap, eta_cap))
            Bs.append(np.clip(S_adj + 0.5 * D, -eta_cap, eta_cap))
        if not As:
            return (-1.0, None, None), []
        A_arr = np.stack(As, axis=0)
        B_arr = np.stack(Bs, axis=0)
        L, _, _ = eval_neg_ln_K_batch(A_arr, B_arr)
        Q, n2, _, ep = quadratic_and_cubic(A_arr, B_arr)
        den = ep * n2 if obj == "main_ratio" else ep * Q
        ok = (n2 > 1e-18) & (ep > 1e-18) & (den > 1e-24)
        vals = np.zeros(len(L), dtype=np.float64)
        vals[ok] = np.abs(L[ok] - Q[ok]) / den[ok]
        order = np.argsort(-vals)
        top = [(float(vals[i]), A_arr[i].copy(), B_arr[i].copy()) for i in order[:6]]
        return top[0], top

    best_main, top_main = eval_cands(cand_main_list, "main_ratio")
    best_rel, top_rel = eval_cands(cand_rel_list, "rel_ratio")
    return best_main, best_rel, top_main, top_rel


def _ratio_obj_and_grad_batch(A, B, objective, sign_dir, fixed_eta_cap=None):
    """Compute signed objective J = sign_dir * (L - Q) / denom and its exact gradient w.r.t. (A, B)."""
    M, q = A.shape
    L, gA_L, gB_L, min_f, max_r, valid = neg_ln_K_and_grad_batch(A, B)
    D = B - A
    D2 = D * D
    n2 = D2.sum(axis=1)
    Q = W_BULK * n2 + (W_FIRST - W_BULK) * D2[:, 0]
    w_vec = np.full(q, W_BULK, dtype=np.float64)
    w_vec[0] = W_FIRST

    gB_Q = 2.0 * w_vec[None, :] * D
    gA_Q = -gB_Q

    sign_arr = np.broadcast_to(np.asarray(sign_dir, dtype=np.float64), (M,))
    num = sign_arr * (L - Q)
    gA_num = sign_arr[:, None] * (gA_L - gA_Q)
    gB_num = sign_arr[:, None] * (gB_L - gB_Q)

    absA = np.abs(A)
    absB = np.abs(B)
    maxA = absA.max(axis=1)
    maxB = absB.max(axis=1)
    eta_pair = np.maximum(maxA, maxB)

    if objective == "rel_err":
        denom = Q
        gA_den = gA_Q
        gB_den = gB_Q
    else:
        eta_used = np.full(M, fixed_eta_cap, dtype=np.float64) if fixed_eta_cap is not None else eta_pair
        if objective == "main_ratio":
            quad = n2
            gB_quad = 2.0 * D
            gA_quad = -gB_quad
        else:
            quad = Q
            gB_quad = gB_Q
            gA_quad = gA_Q
        denom = eta_used * quad
        gA_den = eta_used[:, None] * gA_quad
        gB_den = eta_used[:, None] * gB_quad
        if fixed_eta_cap is None:
            use_A = maxA >= maxB
            idxA = np.argmax(absA, axis=1)
            idxB = np.argmax(absB, axis=1)
            rows_idx = np.arange(M)
            rows_A = rows_idx[use_A]
            rows_B = rows_idx[~use_A]
            if len(rows_A):
                gA_den[rows_A, idxA[use_A]] += np.sign(A[rows_A, idxA[use_A]]) * quad[rows_A]
            if len(rows_B):
                gB_den[rows_B, idxB[~use_A]] += np.sign(B[rows_B, idxB[~use_A]]) * quad[rows_B]

    ok = valid & (n2 > 1e-20) & (eta_pair > 1e-20) & (denom > 1e-24)
    J = np.zeros(M, dtype=np.float64)
    gA = np.zeros((M, q), dtype=np.float64)
    gB = np.zeros((M, q), dtype=np.float64)
    with np.errstate(all="ignore"):
        J[ok] = num[ok] / denom[ok]
        inv_d = 1.0 / denom[ok]
        J_ok = J[ok]
        gA[ok] = (gA_num[ok] - J_ok[:, None] * gA_den[ok]) * inv_d[:, None]
        gB[ok] = (gB_num[ok] - J_ok[:, None] * gB_den[ok]) * inv_d[:, None]
    if objective == "rel_err":
        true_denom = Q
    elif objective == "main_ratio":
        true_denom = eta_pair * n2
    else:
        true_denom = eta_pair * Q
    ok_true = (n2 > 1e-20) & (eta_pair > 1e-20) & (true_denom > 1e-24)
    true_val = np.zeros(M, dtype=np.float64)
    with np.errstate(all="ignore"):
        true_val[ok_true] = np.abs(L[ok_true] - Q[ok_true]) / true_denom[ok_true]
    true_val = np.where(np.isnan(true_val), 0.0, true_val)
    return J, gA, gB, true_val


def _build_initial_starts(q, eta_cap, rng, top_seeds, spectral_seeds, n_total):
    """Build diverse adversarial starting pairs (A0, B0) of shape (n_total, q)."""
    starts = []
    for _, a, b in spectral_seeds:
        starts.append((a.copy(), b.copy()))
    for _, a, b in top_seeds:
        starts.append((a.copy(), b.copy()))

    alt = np.where((np.arange(q) % 2) == 0, eta_cap, -eta_cap)
    starts.append((alt.copy(), -alt.copy()))
    starts.append((alt.copy(), np.roll(-alt, 1)))
    starts.append((np.full(q, -eta_cap), np.full(q, eta_cap)))
    starts.append((np.zeros(q), alt.copy()))
    starts.append((np.full(q, eta_cap), np.full(q, eta_cap * 0.85)))
    starts.append((np.full(q, -eta_cap), np.full(q, -eta_cap * 0.85)))

    k_loc = min(8, q)
    for sgn in (1.0, -1.0):
        a = np.full(q, sgn * eta_cap)
        b = a.copy()
        decay = 0.05 * eta_cap * (0.4 ** np.arange(k_loc))
        b[:k_loc] = np.clip(a[:k_loc] - sgn * decay, -eta_cap, eta_cap)
        starts.append((a, b))

    while len(starts) < n_total:
        mode = len(starts) % 3
        if mode == 0:
            a = rng.uniform(-eta_cap, eta_cap, size=q)
            b = rng.uniform(-eta_cap, eta_cap, size=q)
        elif mode == 1:
            a = eta_cap * rng.choice([-1.0, 1.0], size=q)
            b = np.clip(a + rng.normal(0.0, 0.25 * eta_cap, size=q), -eta_cap, eta_cap)
        else:
            S = eta_cap * rng.choice([-1.0, 1.0], size=q)
            d = rng.normal(size=q)
            d *= (1e-3 * eta_cap) / (np.linalg.norm(d) + 1e-12)
            S_adj = np.sign(S) * np.maximum(0.0, eta_cap - 0.5 * np.abs(d))
            a = np.clip(S_adj - 0.5 * d, -eta_cap, eta_cap)
            b = np.clip(S_adj + 0.5 * d, -eta_cap, eta_cap)
        starts.append((a, b))

    starts = starts[:n_total]
    A0 = np.stack([p[0] for p in starts], axis=0)
    B0 = np.stack([p[1] for p in starts], axis=0)
    return A0, B0


def _run_lbfgs_attack(q, eta_cap, objective, A0, B0, maxiter, pinned=None):
    """A2_adjoint_lbfgs / A4_exact_boundary_pinned: multi-start L-BFGS-B with exact adjoint grad."""
    best_val = -1.0
    best_a = None
    best_b = None
    bounds = [(-eta_cap, eta_cap)] * (2 * q)
    if pinned is not None:
        pin_idx, pin_val = pinned
        bounds[pin_idx] = (pin_val, pin_val)

    for idx in range(len(A0)):
        a_init = A0[idx].copy()
        b_init = B0[idx].copy()
        if pinned is not None:
            x_init = np.concatenate([a_init, b_init])
            x_init[pinned[0]] = pinned[1]
            a_init, b_init = x_init[:q], x_init[q:]
        L0, _, _ = eval_neg_ln_K_batch(a_init[None, :], b_init[None, :])
        Q0, n20, _, ep0 = quadratic_and_cubic(a_init[None, :], b_init[None, :])
        if n20[0] > 1e-20 and ep0[0] > 1e-20:
            den0 = Q0[0] if objective == "rel_err" else (ep0[0] * (n20[0] if objective == "main_ratio" else Q0[0]))
            v0 = float(abs(L0[0] - Q0[0]) / den0) if den0 > 1e-24 else 0.0
            if v0 > best_val:
                best_val, best_a, best_b = v0, a_init.copy(), b_init.copy()

        sgn_init = 1.0 if (L0[0] - Q0[0]) >= 0.0 else -1.0
        signs_to_try = [sgn_init] if idx >= 2 else [1.0, -1.0]
        # Smooth box objective (fixed_cap=eta_cap) for 75% of starts, exact subgrad for 25%
        fixed_cap = eta_cap if ((idx % 4 != 3) and objective != "rel_err") else None
        maxfun = int(max(30, 1.8 * maxiter))

        for sgn in signs_to_try:
            def fun_and_grad(x):
                aa = x[:q][None, :]
                bb = x[q:][None, :]
                J, gA, gB, _ = _ratio_obj_and_grad_batch(aa, bb, objective, sgn, fixed_eta_cap=fixed_cap)
                g = np.concatenate([gA[0], gB[0]])
                if pinned is not None:
                    g[pinned[0]] = 0.0
                return -float(J[0]), -g

            x0 = np.concatenate([a_init, b_init])
            res = minimize(
                fun_and_grad,
                x0,
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
                options={"maxiter": maxiter, "maxfun": maxfun, "ftol": 1e-12, "gtol": 1e-9},
            )
            xf = np.clip(res.x, -eta_cap, eta_cap)
            if pinned is not None:
                xf[pinned[0]] = pinned[1]
            af, bf = xf[:q], xf[q:]
            Lf, _, _ = eval_neg_ln_K_batch(af[None, :], bf[None, :])
            Qf, n2f, _, epf = quadratic_and_cubic(af[None, :], bf[None, :])
            if n2f[0] > 1e-20 and epf[0] > 1e-20:
                denf = Qf[0] if objective == "rel_err" else (epf[0] * (n2f[0] if objective == "main_ratio" else Qf[0]))
                vf = float(abs(Lf[0] - Qf[0]) / denf) if denf > 1e-24 else 0.0
                if vf > best_val:
                    best_val, best_a, best_b = vf, af.copy(), bf.copy()
    return best_val, best_a, best_b


def _run_batched_adam_attack(q, eta_cap, objective, A0, B0, steps, pinned=None):
    """A3_batched_adam_projected: parallel projected Adam ascent with cosine annealing."""
    M = len(A0)
    A = A0.copy()
    B = B0.copy()
    if pinned is not None:
        pin_idx, pin_val = pinned
        if pin_idx < q:
            A[:, pin_idx] = pin_val
        else:
            B[:, pin_idx - q] = pin_val

    sign_dir = np.ones(M, dtype=np.float64)
    sign_dir[M // 2 :] = -1.0

    mA = np.zeros_like(A)
    vA = np.zeros_like(A)
    mB = np.zeros_like(B)
    vB = np.zeros_like(B)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    lr0 = 0.04 * eta_cap

    best_val = -1.0
    best_a = None
    best_b = None

    for step in range(1, steps + 1):
        J, gA, gB, true_val = _ratio_obj_and_grad_batch(A, B, objective, sign_dir, fixed_eta_cap=None)
        j_best = int(np.argmax(true_val))
        if float(true_val[j_best]) > best_val:
            best_val = float(true_val[j_best])
            best_a = A[j_best].copy()
            best_b = B[j_best].copy()

        gnorm = np.sqrt((gA * gA).sum(axis=1) + (gB * gB).sum(axis=1))
        scale = np.where(gnorm > 1e-12, 1.0 / np.maximum(gnorm, 1.0), 0.0)
        gA *= scale[:, None]
        gB *= scale[:, None]

        mA = beta1 * mA + (1.0 - beta1) * gA
        vA = beta2 * vA + (1.0 - beta2) * (gA * gA)
        mB = beta1 * mB + (1.0 - beta1) * gB
        vB = beta2 * vB + (1.0 - beta2) * (gB * gB)

        bc1 = 1.0 - beta1**step
        bc2 = 1.0 - beta2**step
        lr = lr0 * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * step / steps)))

        A = np.clip(A + lr * (mA / bc1) / (np.sqrt(vA / bc2) + eps), -eta_cap, eta_cap)
        B = np.clip(B + lr * (mB / bc1) / (np.sqrt(vB / bc2) + eps), -eta_cap, eta_cap)
        if pinned is not None:
            pin_idx, pin_val = pinned
            if pin_idx < q:
                A[:, pin_idx] = pin_val
            else:
                B[:, pin_idx - q] = pin_val

    _, _, _, true_val = _ratio_obj_and_grad_batch(A, B, objective, sign_dir, fixed_eta_cap=None)
    j_best = int(np.argmax(true_val))
    if float(true_val[j_best]) > best_val:
        best_val = float(true_val[j_best])
        best_a = A[j_best].copy()
        best_b = B[j_best].copy()
    return best_val, best_a, best_b


def run_track2(q, rng, seed_pool, smoke):
    if smoke:
        n_lbfgs, maxiter_lbfgs, b_adam, steps_adam = 4, 25, 16, 40
    elif q <= 64:
        n_lbfgs, maxiter_lbfgs, b_adam, steps_adam = 24, 80, 64, 300
    elif q <= 256:
        n_lbfgs, maxiter_lbfgs, b_adam, steps_adam = 16, 70, 64, 300
    else:
        n_lbfgs, maxiter_lbfgs, b_adam, steps_adam = 10, 60, 32, 300

    rows = []
    verified_candidates = []

    for eta_cap in ETA_ALL:
        in_dom = bool(eta_cap <= 0.25 + 1e-12)
        sp_main, sp_rel, c_main, c_rel = _eval_spectral_attack(q, eta_cap, rng, smoke)

        for objective, sp_best, sp_cands in (
            ("main_ratio", sp_main, c_main),
            ("rel_ratio", sp_rel, c_rel),
        ):
            top_rand = sorted(seed_pool.get((eta_cap, objective), []), key=lambda t: -t[0])[:6]

            a1_val, a1_a, a1_b = sp_best

            A0_l, B0_l = _build_initial_starts(q, eta_cap, rng, top_rand, sp_cands, n_lbfgs)
            a2_val, a2_a, a2_b = _run_lbfgs_attack(q, eta_cap, objective, A0_l, B0_l, maxiter_lbfgs)

            A0_a, B0_a = _build_initial_starts(q, eta_cap, rng, top_rand, sp_cands, b_adam)
            a3_val, a3_a, a3_b = _run_batched_adam_attack(q, eta_cap, objective, A0_a, B0_a, steps_adam)

            a4_val, a4_a, a4_b = -1.0, None, None
            if in_dom:
                pin_specs = [(0, eta_cap), (0, -eta_cap)]
                if q >= 2:
                    pin_specs.append((1, eta_cap))
                n_pin = max(4, n_lbfgs // 3)
                for pspec in pin_specs:
                    A0_p, B0_p = _build_initial_starts(q, eta_cap, rng, top_rand, sp_cands, n_pin)
                    pv, pa, pb = _run_lbfgs_attack(q, eta_cap, objective, A0_p, B0_p, maxiter_lbfgs // 2, pinned=pspec)
                    if pv > a4_val:
                        a4_val, a4_a, a4_b = pv, pa, pb
                A0_pa, B0_pa = _build_initial_starts(q, eta_cap, rng, top_rand, sp_cands, max(16, b_adam // 2))
                pv, pa, pb = _run_batched_adam_attack(
                    q, eta_cap, objective, A0_pa, B0_pa, steps_adam // 2, pinned=(0, eta_cap)
                )
                if pv > a4_val:
                    a4_val, a4_a, a4_b = pv, pa, pb

            family_results = [
                ("A1_spectral_hessian", a1_val, a1_a, a1_b),
                ("A2_adjoint_lbfgs", a2_val, a2_a, a2_b),
                ("A3_batched_adam_projected", a3_val, a3_a, a3_b),
            ]
            if in_dom:
                family_results.append(("A4_exact_boundary_pinned", a4_val, a4_a, a4_b))
            if top_rand:
                family_results.append(("T1_random_seed", top_rand[0][0], top_rand[0][1], top_rand[0][2]))

            win_fam, win_fp64, win_a, win_b = max(family_results, key=lambda t: t[1])
            mp50 = eval_pair_mp50(win_a, win_b, dps=50)
            win_mp50 = mp50["main_ratio_mp50"] if objective == "main_ratio" else mp50["rel_ratio_mp50"]
            fp64_vs_mp50 = (
                abs(win_fp64 - win_mp50) if (math.isfinite(win_fp64) and math.isfinite(win_mp50)) else 0.0
            )
            bound = MAIN_BOUND if objective == "main_ratio" else REL_BOUND
            violated = bool(win_mp50 > bound)

            rows.append(
                dict(
                    q=q,
                    eta_cap=eta_cap,
                    in_domain=in_dom,
                    objective=objective,
                    winning_family=win_fam,
                    a1_spectral_fp64=float(a1_val),
                    a2_lbfgs_fp64=float(a2_val),
                    a3_adam_fp64=float(a3_val),
                    a4_pinned_fp64=float(a4_val) if in_dom else float("nan"),
                    best_fp64=float(win_fp64),
                    best_mp50=float(win_mp50),
                    fp64_mp50_abs_diff=float(fp64_vs_mp50),
                    eta_pair_mp50=mp50["eta_pair_mp50"],
                    norm_Delta_mp50=math.sqrt(mp50["n2_mp50"]),
                    Q_mp50=mp50["Q_mp50"],
                    neg_ln_K_mp50=mp50["neg_ln_K_mp50"],
                    R_signed_mp50=mp50["R_signed_mp50"],
                    min_abs_f_mp50=mp50["min_abs_f_mp50"],
                    max_abs_r_mp50=mp50["max_abs_r_mp50"],
                    K_mp50=mp50["K_mp50"],
                    bound=bound,
                    ratio_over_bound=float(win_mp50 / bound) if math.isfinite(win_mp50) else float("inf"),
                    violated=violated,
                )
            )
            store_coords = (q <= 16) or (abs(eta_cap - 0.25) < 1e-12) or (abs(eta_cap - 0.50) < 1e-12) or violated
            if store_coords:
                verified_candidates.append(
                    dict(
                        track="track2_adversarial",
                        q=q,
                        eta_cap=eta_cap,
                        in_domain=in_dom,
                        objective=objective,
                        winning_family=win_fam,
                        best_fp64=float(win_fp64),
                        best_mp50=float(win_mp50),
                        violated=violated,
                        a=win_a.tolist(),
                        b=win_b.tolist(),
                    )
                )
    return rows, verified_candidates


# ----------------------------------------------------------------------------- Track 3: corollary check
def run_track3(q, rng, smoke):
    if smoke:
        N_rand, n_lbfgs, maxiter_lbfgs, b_adam, steps_adam = 300, 4, 25, 16, 35
    elif q <= 64:
        N_rand, n_lbfgs, maxiter_lbfgs, b_adam, steps_adam = 10000, 12, 55, 48, 220
    elif q <= 256:
        N_rand, n_lbfgs, maxiter_lbfgs, b_adam, steps_adam = 5000, 8, 45, 32, 180
    else:
        N_rand, n_lbfgs, maxiter_lbfgs, b_adam, steps_adam = 2500, 6, 40, 24, 150

    rows = []
    verified_candidates = []
    ensembles = [
        "E1_uniform_interior",
        "E2_boundary_pushed",
        "E3_corners",
        "E4_bimodal_beta",
        "E5_localized_sparse",
        "E6_small_delta_boundary",
    ]

    for c in C_GRID:
        beta = c / math.sqrt(q)
        cor_bound = (20.0 / 3.0) * c / math.sqrt(q)
        in_cor = bool(q >= 16.0 * c * c - 1e-12)
        is_exact_bnd = bool(abs(q - 16.0 * c * c) < 1e-12)

        max_rand_eps = 0.0
        mean_rand_eps_list = []
        best_r_pair = None
        total_rand_pairs = 0
        for ename in ensembles:
            A, B = sample_ensemble(ename, q, beta, N_rand, rng)
            L, _, _ = eval_neg_ln_K_batch(A, B)
            Q, n2, _, ep = quadratic_and_cubic(A, B)
            ok = Q > 1e-20
            if not np.any(ok):
                continue
            L, Q, A, B = L[ok], Q[ok], A[ok], B[ok]
            rel_e = np.abs(L - Q) / Q
            rel_e = np.where(np.isnan(rel_e), 0.0, rel_e)
            total_rand_pairs += int(len(L))
            j = int(np.argmax(rel_e))
            if float(rel_e[j]) > max_rand_eps:
                max_rand_eps = float(rel_e[j])
                best_r_pair = (float(rel_e[j]), A[j].copy(), B[j].copy())
            fin = np.isfinite(rel_e)
            if fin.any():
                mean_rand_eps_list.append(float(rel_e[fin].mean()))

        _, sp_rel, _, c_rel = _eval_spectral_attack(q, beta, rng, smoke)
        sp_cands_err = []
        for _, a, b in c_rel:
            Ls, _, _ = eval_neg_ln_K_batch(a[None, :], b[None, :])
            Qs, _, _, _ = quadratic_and_cubic(a[None, :], b[None, :])
            if Qs[0] > 1e-20:
                sp_cands_err.append((float(abs(Ls[0] - Qs[0]) / Qs[0]), a.copy(), b.copy()))
        sp_cands_err.sort(key=lambda t: -t[0])
        top_r = [best_r_pair] if best_r_pair is not None else []

        A0_l, B0_l = _build_initial_starts(q, beta, rng, top_r, sp_cands_err, n_lbfgs)
        l_val, l_a, l_b = _run_lbfgs_attack(q, beta, "rel_err", A0_l, B0_l, maxiter_lbfgs)

        A0_a, B0_a = _build_initial_starts(q, beta, rng, top_r, sp_cands_err, b_adam)
        a_val, a_a, a_b = _run_batched_adam_attack(q, beta, "rel_err", A0_a, B0_a, steps_adam)

        cands = [("lbfgs", l_val, l_a, l_b), ("adam", a_val, a_a, a_b)]
        if sp_cands_err:
            cands.append(("spectral", sp_cands_err[0][0], sp_cands_err[0][1], sp_cands_err[0][2]))
        if best_r_pair is not None:
            cands.append(("random", best_r_pair[0], best_r_pair[1], best_r_pair[2]))
        win_fam, win_eps_fp64, win_a, win_b = max(cands, key=lambda t: t[1])

        mp50 = eval_pair_mp50(win_a, win_b, dps=50)
        win_eps_mp50 = mp50["rel_err_mp50"]
        cor_ratio_mp50 = float(win_eps_mp50 / cor_bound) if math.isfinite(win_eps_mp50) else float("inf")
        fp64_diff = (
            abs(win_eps_fp64 - win_eps_mp50) if (math.isfinite(win_eps_fp64) and math.isfinite(win_eps_mp50)) else 0.0
        )
        violated = bool(win_eps_mp50 > cor_bound)

        rows.append(
            dict(
                q=q,
                c=c,
                beta=beta,
                q_threshold_16c2=16.0 * c * c,
                in_corollary_domain=in_cor,
                is_exact_boundary=is_exact_bnd,
                corollary_bound=cor_bound,
                n_rand_pairs=total_rand_pairs,
                mean_rand_eps=float(np.mean(mean_rand_eps_list)) if mean_rand_eps_list else 0.0,
                max_rand_eps=max_rand_eps,
                adv_winning_family=win_fam,
                max_adv_eps_fp64=float(win_eps_fp64),
                max_adv_eps_mp50=float(win_eps_mp50),
                fp64_mp50_abs_diff=float(fp64_diff),
                corollary_ratio_mp50=cor_ratio_mp50,
                eta_pair_mp50=mp50["eta_pair_mp50"],
                max_abs_u_mp50=float(mp50["eta_pair_mp50"] / beta) if beta > 0 else 0.0,
                violated=violated,
            )
        )
        if in_cor and (is_exact_bnd or c == 4.0 or q <= 16 or violated):
            verified_candidates.append(
                dict(
                    track="track3_corollary",
                    q=q,
                    c=c,
                    beta=beta,
                    in_domain=in_cor,
                    objective="rel_err",
                    winning_family=win_fam,
                    best_fp64=float(win_eps_fp64),
                    best_mp50=float(win_eps_mp50),
                    corollary_bound=cor_bound,
                    violated=violated,
                    a=win_a.tolist(),
                    b=win_b.tolist(),
                )
            )
    return rows, verified_candidates


# ----------------------------------------------------------------------------- main shard driver
def run_shard(q, out_dir, repo_root, smoke=False):
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    node = os.environ.get("SLURMD_NODENAME", socket.gethostname())
    job_id = os.environ.get("SLURM_JOB_ID", "local")
    print(f"[O4 shard q={q}] start node={node} job={job_id} smoke={smoke}", flush=True)

    rng0 = np.random.default_rng(20261129 + 1000 * q + 17 * 0)
    rng1 = np.random.default_rng(20261129 + 1000 * q + 17 * 1)
    rng2 = np.random.default_rng(20261129 + 1000 * q + 17 * 2)
    rng3 = np.random.default_rng(20261129 + 1000 * q + 17 * 3)

    t0_rows = run_track0(q, repo_root, rng0, smoke)
    print(f"[O4 shard q={q}] track0 done ({time.time()-t0:.1f}s), all_pass={all(r['passed'] for r in t0_rows)}", flush=True)

    t1_rows, seed_pool = run_track1(q, rng1, smoke)
    print(f"[O4 shard q={q}] track1 done ({time.time()-t0:.1f}s), rows={len(t1_rows)}", flush=True)

    t2_rows, t2_cands = run_track2(q, rng2, seed_pool, smoke)
    print(f"[O4 shard q={q}] track2 done ({time.time()-t0:.1f}s), rows={len(t2_rows)}", flush=True)

    t3_rows, t3_cands = run_track3(q, rng3, smoke)
    print(f"[O4 shard q={q}] track3 done ({time.time()-t0:.1f}s), rows={len(t3_rows)}", flush=True)

    def write_csv(name, data):
        p = os.path.join(out_dir, f"shard_q{q}_{name}.csv")
        pd.DataFrame(data).to_csv(p + ".tmp", index=False)
        os.replace(p + ".tmp", p)

    write_csv("exact", t0_rows)
    write_csv("random", t1_rows)
    write_csv("adversarial", t2_rows)
    write_csv("corollary", t3_rows)

    in_t2_main = [r for r in t2_rows if r["in_domain"] and r["objective"] == "main_ratio"]
    in_t2_rel = [r for r in t2_rows if r["in_domain"] and r["objective"] == "rel_ratio"]
    out_t2_main = [r for r in t2_rows if (not r["in_domain"]) and r["objective"] == "main_ratio"]
    in_t3 = [r for r in t3_rows if r["in_corollary_domain"]]

    first_eta_gt5 = None
    for r in sorted(out_t2_main, key=lambda x: x["eta_cap"]):
        if r["best_mp50"] > MAIN_BOUND:
            first_eta_gt5 = r["eta_cap"]
            break

    elapsed = time.time() - t0
    summary = {
        "q": q,
        "smoke": bool(smoke),
        "slurm_node": node,
        "slurm_job_id": job_id,
        "elapsed_sec": elapsed,
        "track0_all_pass": bool(all(r["passed"] for r in t0_rows)),
        "track1_total_pairs": int(sum(r["n_pairs"] for r in t1_rows)),
        "track1_in_domain_max_main_ratio": float(max(r["max_main_ratio"] for r in t1_rows if r["in_domain"])),
        "track1_in_domain_max_rel_ratio": float(max(r["max_rel_ratio"] for r in t1_rows if r["in_domain"])),
        "track2_in_domain_max_main_ratio_mp50": float(max(r["best_mp50"] for r in in_t2_main)),
        "track2_in_domain_max_rel_ratio_mp50": float(max(r["best_mp50"] for r in in_t2_rel)),
        "track2_in_domain_max_fp64_mp50_diff": float(
            max(r["fp64_mp50_abs_diff"] for r in t2_rows if r["in_domain"])
        ),
        "track2_in_domain_violations_main": int(sum(1 for r in in_t2_main if r["violated"])),
        "track2_in_domain_violations_rel": int(sum(1 for r in in_t2_rel if r["violated"])),
        "track2_in_domain_min_abs_f": float(min(r["min_abs_f_mp50"] for r in t2_rows if r["in_domain"])),
        "track2_in_domain_max_abs_r": float(max(r["max_abs_r_mp50"] for r in t2_rows if r["in_domain"])),
        "track3_in_domain_n_c": int(len(in_t3)),
        "track3_in_domain_max_corollary_ratio_mp50": float(
            max(r["corollary_ratio_mp50"] for r in in_t3)
        )
        if in_t3
        else 0.0,
        "track3_in_domain_violations": int(sum(1 for r in in_t3 if r["violated"])),
        "track4_first_eta_above_5": first_eta_gt5,
        "track4_max_main_ratio_out_mp50": float(max(r["best_mp50"] for r in out_t2_main)),
        "track4_min_abs_f_out": float(min(r["min_abs_f_mp50"] for r in out_t2_main)),
        "verified_candidates": t2_cands + t3_cands,
    }
    jp = os.path.join(out_dir, f"shard_q{q}.json")
    with open(jp + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")
    os.replace(jp + ".tmp", jp)
    print(
        f"[O4 shard q={q}] DONE in {elapsed:.1f}s | "
        f"in_main={summary['track2_in_domain_max_main_ratio_mp50']:.6f}/5 "
        f"in_rel={summary['track2_in_domain_max_rel_ratio_mp50']:.6f}/6.667 "
        f"cor_max={summary['track3_in_domain_max_corollary_ratio_mp50']:.6f}/1 "
        f"viol={summary['track2_in_domain_violations_main'] + summary['track2_in_domain_violations_rel'] + summary['track3_in_domain_violations']}",
        flush=True,
    )
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-id", type=int, default=None, help="Index into Q_GRID (0..22)")
    ap.add_argument("--q", type=int, default=None, help="Explicit qubit count q")
    ap.add_argument("--out", required=True, help="Output directory for shard files")
    ap.add_argument("--repo-root", default=None, help="Repository root containing qml_exact/kernels.py")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.q is not None:
        q = args.q
    elif args.shard_id is not None:
        q = Q_GRID[args.shard_id]
    else:
        raise ValueError("Must specify --shard-id or --q")

    if args.repo_root is None:
        here = os.path.dirname(os.path.abspath(__file__))
        repo_root = os.path.dirname(os.path.dirname(here))
    else:
        repo_root = os.path.abspath(args.repo_root)

    run_shard(q, args.out, repo_root, smoke=args.smoke)


if __name__ == "__main__":
    main()
