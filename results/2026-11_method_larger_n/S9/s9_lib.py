"""S9 shared code (verbatim copy of S7 s7_lib.py, only the work-folder constants differ): exact bond-dimension-2 (MPS) fidelity kernel of the BSP circuit as a Triton GPU kernel (any number of qubits, O(d) per pair),
richer-input feature pipeline, parallel libsvm cross-validation.  Nothing patient-level is printed or committed.

Closed form.  The BSP state is psi(b) = prod_i phi_{x_i}(i) exp(i h_i (2 b_i - 1)), x_0 = b_0, x_i = b_i xor b_{i-1}, h_i = angle_i / 2,
phi from Ry Rz H|0>.  So <a|b> = sum_b conj(psi_a(b)) psi_b(b) is a chain of 2x2 transfer matrices; per site with
w0 = conj(phi0_a) phi0_b, w1 = conj(phi1_a) phi1_b, u = conj(z_a) z_b (z = exp(-i h)):
    t0 = v0 w0 + v1 w1 ; t1 = v0 w1 + v1 w0 ; v0' = u t0 ; v1' = conj(u) t1 ; start v = (1, 0), <a|b> = v0 + v1 after the last site.
This is qml_exact.kernels.mps_overlap_block (numpy) ported to a Triton fp64 kernel; the Gram is |<a|b>|^2.  It is not a GEMM, but costs only
about 60 flops per pair and feature, so the full-pool Gram (1.6e9 pairs) at d = 1152 is a few minutes on one A100/H100."""
import os, sys, time
import numpy as np
import torch, triton, triton.language as tl

WORK = os.path.expanduser("~/orcd/pool/s5_scale")      # pools, labels and split of S5 (read only)
WORK9 = os.path.expanduser("~/orcd/pool/s9_scale")     # S9 claims, caches and per-row scores (stay on the cluster)
ECHO = os.path.expanduser("~/orcd/pool/s7_scale")      # S7 echo cohort files (read only, PhysioNet data)


@triton.jit
def _mps_gram(A, B, K, NA, NB, ldk, n, BM: tl.constexpr, BN: tl.constexpr):
    pm = tl.program_id(0); pn = tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM); rn = pn * BN + tl.arange(0, BN)
    mm = rm < NA; mn = rn < NB
    v0r = tl.full((BM, BN), 1.0, tl.float64); v0i = tl.zeros((BM, BN), tl.float64)
    v1r = tl.zeros((BM, BN), tl.float64); v1i = tl.zeros((BM, BN), tl.float64)
    for q in range(n):
        ao = q * NA; bo = q * NB; sa = n * NA; sb = n * NB
        a0r = tl.load(A + ao + rm, mask=mm, other=0.0)[:, None]; a0i = tl.load(A + sa + ao + rm, mask=mm, other=0.0)[:, None]
        a1r = tl.load(A + 2 * sa + ao + rm, mask=mm, other=0.0)[:, None]; a1i = tl.load(A + 3 * sa + ao + rm, mask=mm, other=0.0)[:, None]
        zar = tl.load(A + 4 * sa + ao + rm, mask=mm, other=0.0)[:, None]; zai = tl.load(A + 5 * sa + ao + rm, mask=mm, other=0.0)[:, None]
        b0r = tl.load(B + bo + rn, mask=mn, other=0.0)[None, :]; b0i = tl.load(B + sb + bo + rn, mask=mn, other=0.0)[None, :]
        b1r = tl.load(B + 2 * sb + bo + rn, mask=mn, other=0.0)[None, :]; b1i = tl.load(B + 3 * sb + bo + rn, mask=mn, other=0.0)[None, :]
        zbr = tl.load(B + 4 * sb + bo + rn, mask=mn, other=0.0)[None, :]; zbi = tl.load(B + 5 * sb + bo + rn, mask=mn, other=0.0)[None, :]
        w0r = a0r * b0r + a0i * b0i; w0i = a0r * b0i - a0i * b0r          # conj(a0) b0
        w1r = a1r * b1r + a1i * b1i; w1i = a1r * b1i - a1i * b1r
        ur = zar * zbr + zai * zbi; ui = zar * zbi - zai * zbr             # conj(za) zb
        t0r = v0r * w0r - v0i * w0i + v1r * w1r - v1i * w1i; t0i = v0r * w0i + v0i * w0r + v1r * w1i + v1i * w1r
        t1r = v0r * w1r - v0i * w1i + v1r * w0r - v1i * w0i; t1i = v0r * w1i + v0i * w1r + v1r * w0i + v1i * w0r
        v0r = ur * t0r - ui * t0i; v0i = ur * t0i + ui * t0r              # u t0
        v1r = ur * t1r + ui * t1i; v1i = ur * t1i - ui * t1r              # conj(u) t1
    orr = v0r + v1r; oi = v0i + v1i
    out = orr * orr + oi * oi
    tl.store(K + rm[:, None] * ldk + rn[None, :], out, mask=mm[:, None] & mn[None, :])


def site_pack(F, beta, device="cuda"):
    """(6, n, S) float64 pack of phi0, phi1, z for angles beta * F (S, n)."""
    Ft = torch.as_tensor(np.asarray(F), dtype=torch.float64, device=device) * float(beta)
    half = (Ft / 2.0).T.contiguous()                                    # (n, S)
    c, s = torch.cos(half), torch.sin(half)
    em = torch.polar(torch.ones_like(half), -half); ep = torch.polar(torch.ones_like(half), half)
    phi0 = (c * em - s * ep) / np.sqrt(2.0); phi1 = (s * em + c * ep) / np.sqrt(2.0)
    return torch.stack([phi0.real, phi0.imag, phi1.real, phi1.imag, em.real, em.imag]).contiguous()


def mps_gram(Fa, Fb, beta, unit_diag=False, round8=False, rows=4096, dev="cuda"):
    """K[i, j] = |<psi(beta Fa_i)|psi(beta Fb_j)>|^2 exactly (fp64), float64 numpy (A, B)."""
    A = site_pack(Fa, beta, dev); B = site_pack(Fb, beta, dev)
    n, NA, NB = A.shape[1], A.shape[2], B.shape[2]
    K = np.empty((NA, NB), dtype=np.float64)
    BM, BN = 32, 32
    for a in range(0, NA, rows):
        r = min(rows, NA - a)
        Ablk = A[:, :, a:a + r].contiguous()
        out = torch.empty((r, NB), dtype=torch.float64, device=dev)
        _mps_gram[(triton.cdiv(r, BM), triton.cdiv(NB, BN))](Ablk, B, out, r, NB, NB, n, BM=BM, BN=BN, num_warps=4)
        if round8:
            out = torch.round(out * 1e8) / 1e8
        K[a:a + r] = out.cpu().numpy()
    del A, B; torch.cuda.empty_cache()
    if unit_diag:
        np.fill_diagonal(K, 1.0)
    return K


def gpu_rbf(Fa, Fb, gamma, device="cuda"):
    a = torch.as_tensor(Fa, device=device); b = torch.as_tensor(Fb, device=device)
    d2 = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2 * a @ b.T
    return torch.exp(-gamma * d2.clamp_min(0)).cpu().numpy()


# ------------------------------------------------------------------ richer-input features
def rich_features(Xtr, Xte, d):
    """StandardScaler, PCA(d) (full SVD, deterministic), then ONE global scalar so that the largest absolute training coordinate is 1.
    No per-column min-max (it would blow up the low-variance components when d is large).  Fitted on training rows only."""
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    sc = StandardScaler().fit(Xtr); Ztr, Zte = sc.transform(Xtr), sc.transform(Xte)
    if d < Xtr.shape[1]:
        p = PCA(n_components=d, svd_solver="full", random_state=0).fit(Ztr); Ztr, Zte = p.transform(Ztr), p.transform(Zte)
    s = np.abs(Ztr).max()
    return Ztr / s, Zte / s


def auc_fast(y, s):
    from scipy.stats import rankdata
    r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
