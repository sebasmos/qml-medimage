"""
qml_exact.geometry -- analysis quantities of a kernel: effective rank, concentration statistics,
Huang et al. 2021 geometric difference and model complexity, centred kernel-target alignment and
label variance, synthetic labels.

Trace normalisation (Tr K = N) is used ONLY here, for the Huang quantities; the SVMs of svm.py take
raw kernels.

Validated in:
  * eff_rank: scripts/rbf_rank_matched_multiseed.py:101-110 (copied verbatim), results/2026-11_effrank
    (job 27391563; reproduces 6.94 / 14.09 / 69.80 / 250.99 on the saved seed-0 kernels)
  * trace_normalise, geometric_difference, model_complexity, kta_and_label_variance:
    results/2026-11_kernel_geometry/kernel_geometry_multiseed.py (job 27396517)
  * concentration_full: results/2026-11_scale/scale_regime_multiseed.py::concentration
  * concentration, centre, synthetic_labels, geometry_block: results/2026-11_featuremap_screen/featuremap_screen.py
    (jobs 27402414 + 27406469)
"""
import numpy as np
import scipy.linalg as sla

LAMBDA_REL = [1e-3, 1e-2, 1e-1, 1.0]   # kernel_geometry grid; 1e-2 is the headline value everywhere
TOPK = 50


def eff_rank(K):
    """Shannon effective rank exp(H(p)) of the trace-normalised eigenvalues (clipped at 0, p > 1e-15).
    [scripts/rbf_rank_matched_multiseed.py::eff_rank, verbatim]"""
    K_n = K / np.trace(K)
    eigvals = np.linalg.eigvalsh(K_n)
    eigvals = np.maximum(eigvals, 0)
    s = eigvals.sum()
    if s <= 0:
        return 1.0
    p = eigvals / s
    p = p[p > 1e-15]
    return float(np.exp(-np.sum(p * np.log(p))))


def trace_normalise(K):
    """K * N / Tr K (Huang et al. convention, Tr K = N).  Analysis only.  [kernel_geometry_multiseed.py]"""
    return K * (K.shape[0] / np.trace(K))


def eigh_trace_normalised(K):
    """(w, V) of the trace-normalised kernel, scipy.linalg.eigh."""
    return sla.eigh(trace_normalise(K))


def geometric_difference(wA, VA, wB, VB, lam):
    """g(K_A -> K_B) = sqrt(|| sqrt(K_B) (K_A + lam I)^-1 sqrt(K_B) ||_2) from eigendecompositions
    (w clipped at 0 for the square root and the inverse).  [kernel_geometry_multiseed.py]"""
    N = len(wA)
    sqrtB = (VB * np.sqrt(np.clip(wB, 0.0, None))) @ VB.T
    invA = (VA / (np.clip(wA, 0.0, None) + lam)) @ VA.T
    M = sqrtB @ invA @ sqrtB
    M = 0.5 * (M + M.T)
    top = sla.eigh(M, eigvals_only=True, subset_by_index=[N - 1, N - 1])[0]
    return float(np.sqrt(max(top, 0.0)))


def model_complexity(w, V, y_pm, lam):
    """s_K = y^T (K+lam)^-1 K (K+lam)^-1 y and s_simple = y^T (K+lam)^-1 y for y in {-1, +1}.
    [kernel_geometry_multiseed.py]"""
    a = V.T @ y_pm
    w = np.clip(w, 0.0, None)
    s_K = float(np.sum(a ** 2 * w / (w + lam) ** 2))
    s_simple = float(np.sum(a ** 2 / (w + lam)))
    return s_K, s_simple


def geometric_differences_both(eig, classical, lam):
    """{(direction, classical): g} for direction in {'C->Q', 'Q->C'} given eig = {name: (w, V)}."""
    wQ, VQ = eig['quantum']
    wC, VC = eig[classical]
    return {'C->Q': geometric_difference(wC, VC, wQ, VQ, lam),
            'Q->C': geometric_difference(wQ, VQ, wC, VC, lam)}


def centre(K):
    """Doubly centred kernel H K H, symmetrised.  [featuremap_screen.py::centre]"""
    Kc = K - K.mean(axis=0, keepdims=True) - K.mean(axis=1, keepdims=True) + K.mean()
    return 0.5 * (Kc + Kc.T)


def kta_and_label_variance(K, y_pm, topk=TOPK):
    """Centred kernel-target alignment (Cortes et al. 2012) and cumulative label variance captured by
    the top-k eigenvectors of the centred kernel, k = 1..topk.  [kernel_geometry_multiseed.py]"""
    yc = y_pm - y_pm.mean()
    Kc = K - K.mean(axis=0, keepdims=True) - K.mean(axis=1, keepdims=True) + K.mean()
    Kc = 0.5 * (Kc + Kc.T)
    yy = float(yc @ yc)
    kta = float(yc @ Kc @ yc) / (np.linalg.norm(Kc) * yy)          # <K_c, y_c y_c^T>_F / (||K_c||_F ||y_c y_c^T||_F)
    w, V = sla.eigh(Kc)
    order = np.argsort(w)[::-1][:topk]
    coeff = (V[:, order].T @ yc) ** 2
    v_k = np.cumsum(coeff) / yy
    return kta, v_k


def concentration(K):
    """Brief concentration statistics of a train Gram.  [featuremap_screen.py::concentration]"""
    off = K[~np.eye(len(K), dtype=bool)]
    return {'offdiag_mean': float(off.mean()), 'offdiag_sd': float(off.std()),
            'offdiag_frac_lt_1e-3': float((off < 1e-3).mean()),
            'offdiag_frac_lt_1e-2': float((off < 1e-2).mean()),
            'eff_rank': eff_rank(K)}


def concentration_full(K_round, K_raw):
    """Full concentration statistics (rounded Gram, plus the unrounded off-diagonal mean) and the
    extreme eigenvalues.  [scale_regime_multiseed.py::concentration]"""
    N = K_round.shape[0]
    off = ~np.eye(N, dtype=bool)
    o = K_round[off]
    w = np.linalg.eigvalsh(K_round)
    return {
        'offdiag_mean': float(o.mean()), 'offdiag_median': float(np.median(o)), 'offdiag_std': float(o.std()),
        'offdiag_mean_unrounded': float(K_raw[off].mean()),
        'offdiag_max': float(o.max()),
        'frac_below_1e-3': float((o < 1e-3).mean()), 'frac_above_0.5': float((o > 0.5).mean()),
        'eff_rank': eff_rank(K_round), 'eig_min': float(w.min()), 'eig_max': float(w.max()),
    }


def geometry_block(eig, y_pm, lam, tag=''):
    """g in both directions vs rbf_scale and linear, s_K for the three kernels and Huang's ratios
    s_C / (g^2 s_Q); column names with suffix `tag`.  [featuremap_screen.py::geometry_block]"""
    wQ, VQ = eig['quantum']
    out = {}
    for c, short in [('rbf_scale', 'rbf'), ('linear', 'lin')]:
        wC, VC = eig[c]
        out[f'g_{short}_to_q{tag}'] = geometric_difference(wC, VC, wQ, VQ, lam)
        out[f'g_q_to_{short}{tag}'] = geometric_difference(wQ, VQ, wC, VC, lam)
    sQ, _ = model_complexity(wQ, VQ, y_pm, lam)
    sR, _ = model_complexity(*eig['rbf_scale'], y_pm, lam)
    sL, _ = model_complexity(*eig['linear'], y_pm, lam)
    out.update({f's_q{tag}': sQ, f's_rbf{tag}': sR, f's_lin{tag}': sL,
                f'ratio_rbf{tag}': sR / (out[f'g_rbf_to_q{tag}'] ** 2 * sQ) if sQ > 0 else np.nan,
                f'ratio_lin{tag}': sL / (out[f'g_lin_to_q{tag}'] ** 2 * sQ) if sQ > 0 else np.nan})
    return out


def synthetic_labels(Kq_raw, Kr_raw, lam_rel):
    """huang: y = sign(sqrt(Kc_Q) v), v = top eigenvector of sqrt(Kc_Q) (Kc_RBF + lam I)^-1 sqrt(Kc_Q) on
    the CENTRED, trace-normalised kernels; top1: sign of the top eigenvector of the centred K_Q.
    lam = lam_rel * N.  [featuremap_screen.py::synthetic_labels]"""
    N = len(Kq_raw)
    KcQ = trace_normalise(centre(Kq_raw))
    KcR = trace_normalise(centre(Kr_raw))
    lam = lam_rel * N
    wQ, VQ = sla.eigh(KcQ)
    wR, VR = sla.eigh(KcR)
    sqrtQ = (VQ * np.sqrt(np.clip(wQ, 0.0, None))) @ VQ.T
    invR = (VR / (np.clip(wR, 0.0, None) + lam)) @ VR.T
    M = sqrtQ @ invR @ sqrtQ
    M = 0.5 * (M + M.T)
    wM, vM = sla.eigh(M, subset_by_index=[N - 1, N - 1])
    y_h = np.sign(sqrtQ @ vM[:, 0])
    y_h[y_h == 0] = 1.0
    y_t = np.sign(VQ[:, -1])
    y_t[y_t == 0] = 1.0
    return {'huang': y_h, 'top1': y_t, 'huang_top_eig': float(wM[0]), 'g_centred_rbf_to_q': float(np.sqrt(max(wM[0], 0.0)))}
