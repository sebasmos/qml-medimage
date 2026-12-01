#!/usr/bin/env python
"""
prop_check.py -- results/2026-11_proposition_check

Numerical check of the small-angle form of the fidelity kernel of the one-repetition circuit of the paper
(qml_exact.kernels: H; Rz(a_d) Ry(a_d) on every qubit; CNOT chain cx(d, d+1); Rz(a_d) on every qubit).
Question, design, fixed rules and readings: README.md of this folder (runbook part, committed before the
production run).

Statement that is checked (qubits numbered from 0 here; the paper numbers them from 1).  With
D_d = a'_d - a_d and S_d = (a_d + a'_d) / 2:

  exact form    <psi(a)|psi(a')> = e_+^T  T_{q-1} ... T_1 T_0 (1, 1)^T,
                T_d = [[k p, -i s m], [-i s p, k m]],  k = cos(D_d/2), s = sin(D_d/2),
                p = k^2 - i s sin(S_d),  m = -cos(S_d) (sin(S_d) + i s)
  second order  -ln K(a, a') = Q + R,  Q = 5/4 D_0^2 + 3/4 sum_{d>=1} D_d^2,  |R| <= C eta |D|^2,
                eta = largest absolute angle
  third order   R = -S_1 D_0 D_1 - S_0 D_1^2 / 2 - 1/2 sum_{d>=2} S_d D_d D_{d-1} + fourth order

Parts (one CSV of aggregates each; no per-row value of any dataset is written or printed):
  A  exact.csv      the closed form against the tracked state-vector and matrix-product-state kernels
  B  metric.csv     second derivatives of -ln K at the origin and at constant base angles (metric weights)
  C  synthetic.csv  -ln K against Q and K against the Gaussian, inputs uniform in [-1, 1]^q
  D  real.csv       the same on training rows of the stored subsets of the paper (aggregates over pairs only)
  summary.csv       parts C and D combined over the seeds, one row per data source, q and bandwidth
  rules.csv         the fixed rules R1 to R5 evaluated on the files above
  E  extreme.csv    (amendment of 15 Nov 2026, descriptive, no rule) search for the largest
                    |R| / (eta |D|^2) over pairs of angle vectors with a given largest angle eta

Amendment of 15 Nov 2026 (infrastructure): a part whose CSV exists in --out is not recomputed; parts C and
D keep one file of aggregates per unit under <out>/_parts and skip the units already there.

  python prop_check.py --out <dir> [--parts ABCD] [--smoke]
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
from qml_exact import kernels  # noqa: E402

W_FIRST, W_BULK = 1.25, 0.75
BETA_NAMES = ['1', '1/2', '1/4', '1/8', '1/16', '1/sqrt(q/16)']


def beta_of(name, q):
    return {'1': 1.0, '1/2': 0.5, '1/4': 0.25, '1/8': 0.125, '1/16': 0.0625,
            '1/sqrt(q/16)': 1.0 / np.sqrt(q / 16.0)}[name]


# ----------------------------------------------------------------------------- closed form
def log_kernel_closed(A, B):
    """ln K[i, j] for angle rows A[i], B[j] by the 2 x 2 transfer matrices of the docstring, with the
    vector renormalised at every site (no underflow at large q)."""
    Na, q = A.shape
    Nb = B.shape[0]
    vp = np.ones((Na, Nb), dtype=np.complex128)
    vm = np.ones((Na, Nb), dtype=np.complex128)
    logn = np.zeros((Na, Nb))
    for d in range(q):
        a = A[:, d][:, None]
        b = B[:, d][None, :]
        D = b - a
        S = 0.5 * (a + b)
        k, s = np.cos(0.5 * D), np.sin(0.5 * D)
        p = k * k - 1j * s * np.sin(S)
        m = -np.cos(S) * (np.sin(S) + 1j * s)
        new_p = k * p * vp - 1j * s * m * vm
        new_m = -1j * s * p * vp + k * m * vm
        scale = np.abs(new_p) + np.abs(new_m)
        scale[scale == 0.0] = 1.0
        vp, vm = new_p / scale, new_m / scale
        logn += np.log(scale)
    with np.errstate(divide='ignore'):
        return 2.0 * (logn + np.log(np.abs(vp)))


def quadratic_forms(A, B):
    """Q (weights 5/4, 3/4), the isotropic 3/4 |D|^2, the third-order form Q3 and |D|^2, for all pairs."""
    D = B[None, :, :] - A[:, None, :]
    S = 0.5 * (B[None, :, :] + A[:, None, :])
    D2 = D * D
    n2 = D2.sum(axis=2)
    Q = W_BULK * n2 + (W_FIRST - W_BULK) * D2[:, :, 0]
    cubic = np.zeros_like(n2)
    q = A.shape[1]
    if q >= 2:
        cubic -= S[:, :, 1] * D[:, :, 0] * D[:, :, 1] + 0.5 * S[:, :, 0] * D2[:, :, 1]
    if q >= 3:
        cubic -= 0.5 * (S[:, :, 2:] * D[:, :, 2:] * D[:, :, 1:-1]).sum(axis=2)
    return Q, W_BULK * n2, Q + cubic, n2


def pair_stats(L, A):
    """Aggregates over the pairs i < j of one sample of angle rows A (N, q); L = -ln K (N, N)."""
    N = A.shape[0]
    iu = np.triu_indices(N, 1)
    Q, Qiso, Q3, n2 = quadratic_forms(A, A)
    L, Q, Qiso, Q3, n2 = L[iu], Q[iu], Qiso[iu], Q3[iu], n2[iu]
    eta = float(np.abs(A).max())
    K = np.exp(-L)
    Ka, Ki = np.exp(-Q), np.exp(-Qiso)
    R = L - Q

    def corr(x, y):
        if x.std() == 0.0 or y.std() == 0.0:
            return np.nan
        return float(np.corrcoef(x, y)[0, 1])

    return dict(
        n_pairs=len(L), eta=eta, mean_Q=float(Q.mean()), mean_neglnK=float(L.mean()),
        max_abs_R=float(np.abs(R).max()), mean_abs_R=float(np.abs(R).mean()),
        max_rel_R=float((np.abs(R) / Q).max()), mean_rel_R=float((np.abs(R) / Q).mean()),
        C_hat=float((np.abs(R) / (eta * n2)).max()),
        C3_hat=float((np.abs(L - Q3) / (eta * eta * n2)).max()),
        max_abs_dK_weighted=float(np.abs(K - Ka).max()), mean_abs_dK_weighted=float(np.abs(K - Ka).mean()),
        max_abs_dK_isotropic=float(np.abs(K - Ki).max()), mean_abs_dK_isotropic=float(np.abs(K - Ki).mean()),
        corr_K_isotropic=corr(K, Ki), corr_neglnK_dist2=corr(L, n2),
        slope_neglnK_dist2=float((L * n2).sum() / (n2 * n2).sum()),
        median_K=float(np.median(K)), share_K_below_0p001=float((K < 1e-3).mean()))


# ----------------------------------------------------------------------------- part A
def part_a(out, smoke):
    rows = []
    rng = np.random.default_rng(20261114)
    q_sv = [1, 2, 4, 8] if smoke else [1, 2, 3, 4, 8, 12]
    q_mps = [2, 16, 64] if smoke else [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 1152]
    N = 24 if smoke else 64
    for kind, qs in (('state_vector', q_sv), ('mps', q_mps)):
        for q in qs:
            for bname in ['1', '1/4', '1/sqrt(q/16)']:
                beta = beta_of(bname, q)
                A = beta * rng.uniform(-1, 1, size=(N, q))
                B = beta * rng.uniform(-1, 1, size=(N, q))
                lnK = log_kernel_closed(A, B)
                Kc = np.exp(lnK)
                if kind == 'state_vector':
                    Kt = kernels.gram_abs2(kernels.bsp_statevectors(A), kernels.bsp_statevectors(B))
                else:
                    Kt = kernels.mps_kernel(A, B, round8=False)
                ok = Kt > 1e-250
                rel = np.abs(np.log(Kt[ok]) - lnK[ok]).max() if ok.any() else np.nan
                rows.append(dict(reference=kind, q=q, beta_name=bname, beta=beta, n_pairs=N * N,
                                 max_abs_dK=float(np.abs(Kc - Kt).max()),
                                 max_abs_dlnK_where_K_above_1em250=float(rel),
                                 min_K_reference=float(Kt.min())))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, 'exact.csv'), index=False, float_format='%.6g')
    return df


# ----------------------------------------------------------------------------- part B
def neglnk_sv(x, q):
    """-ln K(a, a') from the tracked state vector; x = (a, a') stacked, shape (M, 2q)."""
    pa = kernels.bsp_statevectors(x[:, :q])
    pb = kernels.bsp_statevectors(x[:, q:])
    return -np.log(np.abs(np.einsum('ij,ij->i', pa.conj(), pb)) ** 2)


def part_b(out, smoke):
    rows = []
    h = 1e-3
    for q in ([1, 2, 4] if smoke else [1, 2, 3, 4, 6, 8, 10]):
        for base in [0.0, 0.125, 0.25, 0.5, 1.0]:
            x0 = np.full(2 * q, base)
            n = 2 * q
            H = np.zeros((n, n))
            pts, idx = [], []
            for i in range(n):
                for j in range(i, n):
                    for si, sj in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                        x = x0.copy()
                        x[i] += si * h
                        x[j] += sj * h
                        pts.append(x)
                    idx.append((i, j))
            f = neglnk_sv(np.array(pts), q).reshape(-1, 4)
            for (i, j), v in zip(idx, f):
                H[i, j] = H[j, i] = (v[0] - v[1] - v[2] + v[3]) / (4 * h * h)
            g = 0.5 * H[:q, :q]                       # -ln K = sum g_ij D_i D_j + higher order
            cross = 0.5 * H[:q, q:]                   # must equal -g if the form depends on D only
            off = g - np.diag(np.diag(g))
            nn = np.array([g[d, d + 1] for d in range(q - 1)])
            far = np.array([abs(g[i, j]) for i in range(q) for j in range(i + 2, q)])
            rows.append(dict(
                q=q, base_angle=base,
                g_first=g[0, 0],
                g_second=g[1, 1] if q >= 2 else np.nan,
                g_bulk_min=g[2:, 2:].diagonal().min() if q >= 3 else np.nan,
                g_bulk_max=g[2:, 2:].diagonal().max() if q >= 3 else np.nan,
                g_first_second=nn[0] if q >= 2 else np.nan,
                g_neighbour_min=nn[1:].min() if q >= 3 else np.nan,
                g_neighbour_max=nn[1:].max() if q >= 3 else np.nan,
                max_abs_g_distance_2_or_more=far.max() if len(far) else np.nan,
                max_abs_off_diagonal=np.abs(off).max() if q >= 2 else 0.0,
                max_abs_cross_block_plus_g=np.abs(cross + g).max(),
                predicted_g_second=0.75 - 0.5 * base, predicted_g_first_second=-0.5 * base,
                predicted_g_neighbour=-0.25 * base))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, 'metric.csv'), index=False, float_format='%.8g')
    return df


# ----------------------------------------------------------------------------- part C
def _unit(out, name, fn):
    """Resumable unit: rows of aggregates kept under <out>/_parts/<name>.csv."""
    d = os.path.join(out, '_parts')
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, name + '.csv')
    if os.path.exists(p):
        return pd.read_csv(p).to_dict('records')
    r = fn()
    pd.DataFrame(r).to_csv(p + '.tmp', index=False)
    os.replace(p + '.tmp', p)
    return r


def part_c(out, smoke):
    rows = []
    qs = [2, 16, 64] if smoke else [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 1152]
    seeds = [0] if smoke else [0, 1, 2, 3, 4]
    N = 40 if smoke else 160
    for q in qs:
        for seed in seeds:
            def unit(q=q, seed=seed):
                out_rows = []
                U = np.random.default_rng(1000 * q + seed).uniform(-1, 1, size=(N, q))
                for bname in BETA_NAMES:
                    beta = beta_of(bname, q)
                    A = beta * U
                    L = -log_kernel_closed(A, A)
                    out_rows.append(dict(data='uniform', q=q, beta_name=bname, beta=beta, seed=seed, n_rows=N,
                                         **pair_stats(L, A)))
                return out_rows
            rows += _unit(out, f'C_q{q}_s{seed}', unit)
        print(f'part C q={q} done', flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, 'synthetic.csv'), index=False, float_format='%.6g')
    return df


# ----------------------------------------------------------------------------- part D
def prepare_train_only(q, X_tr, X_te):
    """The train-only preprocessing of results/2026-11_scale_v3/run.py::prepare (standard scaler, PCA to q
    components, MinMax to [-1, 1], every step fitted on the training rows; q == 'full' skips the PCA)."""
    from sklearn.preprocessing import MinMaxScaler, StandardScaler
    from qml_exact import data
    if q == 'full':
        std = StandardScaler().fit(X_tr)
        F_tr = std.transform(X_tr)
        F_tr = MinMaxScaler(feature_range=(-1, 1)).fit(F_tr).transform(F_tr)
    else:
        F_tr, _ = data.data_prepare_cv(int(q), X_tr, X_te, fix_leakage=True, pi_angles=False)
    return np.asarray(F_tr, dtype=np.float64)


def part_d(out, smoke):
    from qml_exact import data
    rows = []
    models = ['rad-dino'] if smoke else ['medsiglip-448', 'rad-dino', 'vit-patch32-cls']
    qs = [16, 64] if smoke else [16, 32, 64, 128, 256, 512, 'full']
    seeds = [0] if smoke else [0, 1, 2, 3, 4]
    N = 60 if smoke else 400
    for model in models:
        for seed in seeds:
            pp = os.path.join(out, '_parts', f'D_{model}_s{seed}.csv')
            if os.path.exists(pp):
                rows += pd.read_csv(pp).to_dict('records')
                print(f'part D {model} seed={seed} kept', flush=True)
                continue
            n0 = len(rows)
            X, y, _, _ = data.load_xy_model(model, seed)
            X_tr, _, _, _, X_te, _ = data.split_like_qsvm(X, y, seed)
            del X, y
            pick = None
            for q in qs:
                F = prepare_train_only(q, X_tr, X_te)
                if pick is None:
                    pick = np.sort(np.random.default_rng(seed).choice(F.shape[0], size=N, replace=False))
                F = F[pick]
                n = F.shape[1]
                var_f = float(F.var())
                for bname in ['1', '1/4', '1/sqrt(q/16)']:
                    beta = beta_of(bname, n)
                    A = beta * F
                    L = -log_kernel_closed(A, A)
                    st = pair_stats(L, A)
                    g_eff = W_BULK * beta * beta
                    g_scale = 1.0 / (n * var_f)
                    rows.append(dict(data=model, q=n, q_label=str(q), beta_name=bname, beta=beta, seed=seed,
                                     n_rows=N, feature_variance=var_f, mean_abs_feature=float(np.abs(F).mean()),
                                     gamma_gaussian=g_eff, gamma_scale=g_scale,
                                     gamma_gaussian_over_gamma_scale=g_eff / g_scale, **st))
            os.makedirs(os.path.dirname(pp), exist_ok=True)
            pd.DataFrame(rows[n0:]).to_csv(pp + '.tmp', index=False)
            os.replace(pp + '.tmp', pp)
            print(f'part D {model} seed={seed} done', flush=True)
    df = pd.DataFrame(rows)
    df['q_label'] = df['q_label'].astype(str)
    df.to_csv(os.path.join(out, 'real.csv'), index=False, float_format='%.6g')
    return df


# ----------------------------------------------------------------------------- part E (descriptive)
def _ratio(A, B):
    """|R| / (eta |D|^2) for the row pairs (A[i], B[i]); eta is the largest absolute angle of the pair."""
    best = np.empty(A.shape[0])
    for a in range(0, A.shape[0], 4096):
        x, y = A[a:a + 4096], B[a:a + 4096]
        D = y - x
        n2 = (D * D).sum(axis=1)
        Q = W_BULK * n2 + (W_FIRST - W_BULK) * D[:, 0] ** 2
        lnK = np.array([log_kernel_closed(x[i:i + 1], y[i:i + 1])[0, 0] for i in range(x.shape[0])])
        eta = np.maximum(np.abs(x).max(axis=1), np.abs(y).max(axis=1))
        with np.errstate(divide='ignore', invalid='ignore'):
            r = np.abs(-lnK - Q) / (eta * n2)
        r[~np.isfinite(r)] = 0.0
        best[a:a + 4096] = r
    return best


def part_e(out, smoke):
    """Search for the largest |R| / (eta |D|^2) at a given largest angle eta: every pair of corners of
    [-eta, eta]^q (q up to 6), random corners and random interior points (larger q), then a random local
    search from the best pair.  Descriptive: a lower bound on the worst case, no rule is read on it."""
    rows = []
    rng = np.random.default_rng(20261115)
    qs = [2, 4] if smoke else [2, 3, 4, 5, 6, 8, 12, 16]
    for q in qs:
        for eta in [0.5, 0.25, 0.125, 0.0625]:
            if q <= 6:
                c = np.array(np.meshgrid(*[[-1.0, 1.0]] * q)).reshape(q, -1).T
                ia, ib = np.meshgrid(np.arange(len(c)), np.arange(len(c)))
                keep = ia.ravel() != ib.ravel()
                A, B = eta * c[ia.ravel()[keep]], eta * c[ib.ravel()[keep]]
                kind = 'all corner pairs'
            else:
                n = 500 if smoke else 20000
                A = eta * rng.choice([-1.0, 1.0], size=(n, q))
                B = eta * rng.choice([-1.0, 1.0], size=(n, q))
                keep = np.abs(A - B).sum(axis=1) > 0
                A, B = A[keep], B[keep]
                kind = 'random corner pairs'
            r = _ratio(A, B)
            i = int(r.argmax())
            best, xa, xb = float(r[i]), A[i].copy(), B[i].copy()
            corner_best = best
            n = 500 if smoke else 20000
            Ar, Br = eta * rng.uniform(-1, 1, size=(n, q)), eta * rng.uniform(-1, 1, size=(n, q))
            rr = _ratio(Ar, Br)
            random_best = float(rr.max())
            if random_best > best:
                j = int(rr.argmax())
                best, xa, xb = random_best, Ar[j].copy(), Br[j].copy()
            step = 0.25 * eta
            for it in range(20 if smoke else 200):
                Ca = np.clip(xa + step * rng.normal(size=(64, q)), -eta, eta)
                Cb = np.clip(xb + step * rng.normal(size=(64, q)), -eta, eta)
                rc = _ratio(Ca, Cb)
                j = int(rc.argmax())
                if rc[j] > best:
                    best, xa, xb = float(rc[j]), Ca[j].copy(), Cb[j].copy()
                else:
                    step = max(step * 0.9, 1e-4 * eta)
            rows.append(dict(q=q, eta=eta, search=kind, n_start_pairs=len(A), best_corner_ratio=corner_best,
                             best_random_interior_ratio=random_best, best_ratio_after_local_search=best,
                             best_pair_is_alternating_sign=bool(np.all(np.sign(xa[1:]) == -np.sign(xa[:-1]))),
                             eta_of_best_pair=float(max(np.abs(xa).max(), np.abs(xb).max()))))
        print(f'part E q={q} done', flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, 'extreme.csv'), index=False, float_format='%.6g')
    return df


# ----------------------------------------------------------------------------- summary over seeds
def summary(out):
    """One row per data source, qubit count and bandwidth: the per-seed aggregates of parts C and D combined
    over the seeds (mean of the means, largest of the maxima)."""
    frames = [pd.read_csv(os.path.join(out, f)) for f in ('synthetic.csv', 'real.csv')
              if os.path.exists(os.path.join(out, f))]
    if not frames:
        return None
    c = pd.concat(frames, ignore_index=True)
    if 'gamma_gaussian_over_gamma_scale' not in c:
        c['gamma_gaussian_over_gamma_scale'] = np.nan
    g = c.groupby(['data', 'q', 'beta_name'], sort=False)
    s = g.agg(beta=('beta', 'first'), n_seeds=('seed', 'nunique'), n_pairs_per_seed=('n_pairs', 'first'),
              eta_max=('eta', 'max'), mean_Q=('mean_Q', 'mean'), mean_neglnK=('mean_neglnK', 'mean'),
              mean_rel_R=('mean_rel_R', 'mean'), max_rel_R=('max_rel_R', 'max'),
              max_abs_R=('max_abs_R', 'max'), C_hat=('C_hat', 'max'), C3_hat=('C3_hat', 'max'),
              mean_abs_dK_weighted=('mean_abs_dK_weighted', 'mean'),
              max_abs_dK_weighted=('max_abs_dK_weighted', 'max'),
              mean_abs_dK_isotropic=('mean_abs_dK_isotropic', 'mean'),
              max_abs_dK_isotropic=('max_abs_dK_isotropic', 'max'),
              corr_K_isotropic_min=('corr_K_isotropic', 'min'),
              corr_neglnK_dist2_min=('corr_neglnK_dist2', 'min'),
              slope_neglnK_dist2_mean=('slope_neglnK_dist2', 'mean'),
              median_K_mean=('median_K', 'mean'), share_K_below_0p001_max=('share_K_below_0p001', 'max'),
              gamma_gaussian_over_gamma_scale_mean=('gamma_gaussian_over_gamma_scale', 'mean')).reset_index()
    s.to_csv(os.path.join(out, 'summary.csv'), index=False, float_format='%.6g')
    return s


# ----------------------------------------------------------------------------- rules
def rules(out):
    rows = []

    def add(rule, text, value, limit, ok):
        rows.append(dict(rule=rule, statement=text, value=value, limit=limit, holds=bool(ok)))

    p = os.path.join(out, 'exact.csv')
    if os.path.exists(p):
        a = pd.read_csv(p)
        v = max(a['max_abs_dK'].max(), a['max_abs_dlnK_where_K_above_1em250'].max())
        add('R1', 'closed form equals the tracked kernels (largest absolute difference of a kernel entry '
                  'and of its logarithm)', v, 1e-10, v <= 1e-10)
    p = os.path.join(out, 'metric.csv')
    if os.path.exists(p):
        b = pd.read_csv(p)
        o = b[b['base_angle'] == 0.0]
        dev = max(np.abs(o['g_first'] - W_FIRST).max(),
                  np.abs(o['g_second'].dropna() - W_BULK).max(),
                  np.abs(o['g_bulk_min'].dropna() - W_BULK).max(),
                  np.abs(o['g_bulk_max'].dropna() - W_BULK).max(),
                  o['max_abs_off_diagonal'].max(), o['max_abs_cross_block_plus_g'].max())
        add('R2', 'metric at the origin is diag(5/4, 3/4, ..., 3/4) and the form depends on the difference '
                  'only (largest deviation of an entry)', dev, 1e-4, dev <= 1e-4)
    frames = [pd.read_csv(os.path.join(out, f)) for f in ('synthetic.csv', 'real.csv')
              if os.path.exists(os.path.join(out, f))]
    if frames:
        c = pd.concat(frames, ignore_index=True)
        small = c[c['eta'] <= 0.5 + 1e-12]
        v = small['C_hat'].max()
        add('R3', 'remainder of the second-order form: largest |R| / (eta |D|^2) over all configurations '
                  'with eta <= 1/2', v, 1.0, v <= 1.0)
        v = small['C3_hat'].max()
        add('R4', 'remainder after the third-order term: largest |-ln K - Q3| / (eta^2 |D|^2) over all '
                  'configurations with eta <= 1/2', v, 2.0, v <= 2.0)
        u = c[c['data'] == 'uniform']
        hi = u[u['beta_name'] == '1/8'].groupby('q')['C3_hat'].max()
        lo = u[u['beta_name'] == '1/16'].groupby('q')['C3_hat'].max()
        v = float((lo / hi).max())
        add('R5', 'the third-order remainder is of fourth order: largest ratio, over q, of the R4 quantity at '
                  'bandwidth 1/16 to that at 1/8 (uniform inputs)', v, 1.25, v <= 1.25)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, 'rules.csv'), index=False, float_format='%.6g')
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--parts', default='ABCDE')
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    print('imports done, start of the parts', flush=True)
    files = dict(A='exact.csv', B='metric.csv', C='synthetic.csv', D='real.csv', E='extreme.csv')
    for name, fn in (('A', part_a), ('B', part_b), ('C', part_c), ('D', part_d), ('E', part_e)):
        if name in a.parts:
            if os.path.exists(os.path.join(a.out, files[name])):
                print(f'part {name}: file exists, kept', flush=True)
                continue
            df = fn(a.out, a.smoke)
            print(f'part {name}: {len(df)} rows, {time.time() - t0:.0f} s', flush=True)
    summary(a.out)
    r = rules(a.out)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_colwidth', 110)
    print(r.to_string(index=False))
    print(f'done in {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
