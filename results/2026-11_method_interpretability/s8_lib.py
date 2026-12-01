"""S8 shared code: S5 hyperparameters, GPU Pauli expectation features, mid-cut entanglement spectrum, model wrappers whose decision function can be
re-evaluated on modified test features (occlusion, permutation, Shapley), product-state (noCX) kernel, metadata references.
Nothing patient-level is printed or committed; features, scores and metadata live in ~/orcd/pool/s8_interp (PhysioNet DUA)."""
import json, os, sys
_REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."] * 2))  # repo root
import numpy as np
import s5_lib as L5                                         # copy of the S5 library (GPU statevectors, GPU Gram, AUC, bootstrap)

S5PARTS = os.path.join(_REPO, "results/2026-11_method_larger_n/S5/parts")
W8 = os.path.expanduser("~/orcd/pool/s8_interp")
PA = ["X", "Y", "Z"]
TYPES = PA + [a + b for a in PA for b in PA]                # 12 observable types: 3 single-qubit, 9 two-qubit (nearest neighbour)


def s5_hyper(enc, q, N, d):
    rows = json.load(open(f"{S5PARTS}/large_ins_{enc}_{q}_{N}_{d}.json"))
    out = {}
    for r in rows:
        h = {k: float(v) for k, v in (kv.split("=") for kv in r["hyper"].split(";"))}
        out[r["method"]] = dict(h=h, auc=r["auc"], n_sv=r["n_sv"])
    return out


def auc(y, s):
    return float(L5.auc_fast(y, s))


# ------------------------------------------------------------------ Pauli expectation features (exact, from statevectors)
def pauli_columns(n):
    """Column list: singles in the layout x(n), y(n), z(n) (as pqk_mps.pqk_bloch_mps), then pairs (k, a, b) in k-major order.  Each entry: ops dict, type index."""
    cols = []
    for P in PA:
        for k in range(n):
            cols.append(({k: P}, TYPES.index(P)))
    for k in range(n - 1):
        for a in PA:
            for b in PA:
                cols.append(({k: a, k + 1: b}, TYPES.index(a + b)))
    return cols


def col_qubits(n):
    return [sorted(ops.keys()) for ops, _ in pauli_columns(n)]


def pauli_features(psi, n, chunk=400):
    import torch
    S, D = psi.shape
    dev = psi.device
    idx = torch.arange(D, device=dev)
    cols = pauli_columns(n)
    groups = {}
    for ci, (ops, _) in enumerate(cols):
        xm = 0
        coef = torch.ones(D, dtype=torch.complex128, device=dev)
        for k, P in ops.items():
            bit = (idx >> (n - 1 - k)) & 1
            if P in "XY":
                xm |= 1 << (n - 1 - k)
            if P == "Y":
                coef = coef * (1j * (2 * bit - 1)).to(torch.complex128)       # Y[j, j^1] = +i for output bit 1, -i for output bit 0
            if P == "Z":
                coef = coef * (1 - 2 * bit).to(torch.complex128)
        groups.setdefault(xm, []).append((ci, coef))
    out = torch.empty((S, len(cols)), dtype=torch.float64, device=dev)
    for a in range(0, S, chunk):
        p = psi[a:a + chunk]; pc = p.conj()
        for xm, lst in groups.items():
            pp = p[:, idx ^ xm] if xm else p
            prod = pc * pp
            for ci, coef in lst:
                out[a:a + chunk, ci] = (prod @ coef).real
            del prod
    return out.cpu().numpy()


# ------------------------------------------------------------------ entanglement across the middle cut
def mid_cut(psi, n, chunk=400):
    """psi (S, 2^n) complex GPU.  Returns entropy in bits (S,), top-3 Schmidt weights (S, 3).  Qubit 0 is the most significant bit."""
    import torch
    h = n // 2; D1, D2 = 2 ** h, 2 ** (n - h)
    ent, top = [], []
    for a in range(0, psi.shape[0], chunk):
        M = psi[a:a + chunk].to(torch.complex128).reshape(-1, D1, D2)
        ev = torch.linalg.eigvalsh(M @ M.conj().transpose(1, 2)).clamp_min(0)
        e = torch.where(ev > 1e-13, -ev * torch.log2(ev.clamp_min(1e-300)), torch.zeros_like(ev)).sum(1)
        ent.append(e.cpu().numpy()); top.append(ev[:, -3:].flip(1).cpu().numpy())
    return np.concatenate(ent), np.concatenate(top)


def gram_spectrum(K):
    import torch
    t = torch.as_tensor(np.asarray(K), dtype=torch.float64, device="cuda")
    lam = torch.linalg.eigvalsh(t).clamp_min(0).cpu().numpy()[::-1]
    del t
    p = lam / lam.sum(); nz = p > 0
    return dict(eff_rank=float(np.exp(-(p[nz] * np.log(p[nz])).sum())), top10_mass=float(p[:10].sum()), top1_mass=float(p[0]),
                n_above_1e6=int((lam > 1e-6 * lam[0]).sum()), n=int(len(lam)), top20=[float(x) for x in p[:20]])


# ------------------------------------------------------------------ models with re-evaluable decision functions
def cdt():
    """State precision.  complex128 on GPUs with fast FP64 (A100, H100, H200); complex64 elsewhere (L40S: FP64 matrix multiply is about 1/64 of FP32, the queue for FP64 cards is days).
    S8_PREC=c64|c128 overrides.  The AUC gate against the S5 refit (5e-4) is checked for every task whichever precision was used, and the precision is recorded."""
    import torch
    pr = os.environ.get("S8_PREC")
    if pr is None:
        nm = torch.cuda.get_device_name(0)
        pr = "c128" if any(k in nm for k in ("H100", "H200", "A100")) else "c64"
    return torch.complex128 if pr == "c128" else torch.complex64


def _kern_blocks(p, ps_sv):
    blk = p.conj() @ ps_sv.T
    K = (blk.real ** 2 + blk.imag ** 2).to(__import__("torch").float64)
    return K


class QModel:
    """Exact fidelity-kernel SVM (libsvm, precomputed Gram, balanced).  dec(F) = sum_i alpha_i y_i K(F, x_i) + b over the support vectors."""
    def __init__(self, Ftr, ytr, beta, C, keep_gram=False):
        import torch
        from sklearn.svm import SVC
        self.beta = beta; self.torch = torch
        self.cdt = cdt()
        ps = L5.gpu_statevectors(Ftr, beta, cdt=self.cdt)
        K = L5.gpu_gram(ps, ps, unit_diag=True)
        svc = SVC(kernel="precomputed", C=C, class_weight="balanced").fit(K, ytr)
        self.spec = gram_spectrum(K) if keep_gram else None
        del K
        sv = torch.as_tensor(svc.support_, device="cuda")
        self.ps_sv = ps[sv].contiguous(); del ps; torch.cuda.empty_cache()
        self.dual = torch.as_tensor(svc.dual_coef_[0], dtype=torch.float64, device="cuda"); self.b = float(svc.intercept_[0]); self.n_sv = len(svc.support_)

    def dec(self, Fm, chunk=1200):
        torch = self.torch
        Ft = torch.as_tensor(self.beta * np.asarray(Fm), dtype=torch.float64, device="cuda")
        out = np.empty(len(Fm))
        for a in range(0, len(Fm), chunk):
            p = L5._gpu_sv(Ft[a:a + chunk], torch, self.cdt)
            K = torch.round(_kern_blocks(p, self.ps_sv) * 1e8) / 1e8
            out[a:a + chunk] = (K @ self.dual + self.b).cpu().numpy(); del p, K
        return out


class RModel:
    def __init__(self, Ftr, ytr, gam, C, keep_gram=False):
        import torch
        from sklearn.svm import SVC
        self.torch = torch; self.gam = gam
        K = L5.gpu_rbf(Ftr, Ftr, gam)
        svc = SVC(kernel="precomputed", C=C, class_weight="balanced").fit(K, ytr)
        self.spec = gram_spectrum(K) if keep_gram else None
        self.Xsv = torch.as_tensor(Ftr[svc.support_], device="cuda"); self.dual = torch.as_tensor(svc.dual_coef_[0], dtype=torch.float64, device="cuda")
        self.b = float(svc.intercept_[0]); self.n_sv = len(svc.support_)

    def dec(self, Fm):
        torch = self.torch
        a = torch.as_tensor(np.asarray(Fm), dtype=torch.float64, device="cuda"); b = self.Xsv
        d2 = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2 * a @ b.T
        return (torch.exp(-self.gam * d2.clamp_min(0)) @ self.dual + self.b).cpu().numpy()


class LRModel:
    def __init__(self, Ftr, ytr, C):
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        self.pipe = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=300, C=C)).fit(Ftr, ytr)

    def dec(self, Fm):
        return self.pipe.decision_function(np.asarray(Fm))


# ------------------------------------------------------------------ product-state (noCX) variant: the same circuit without the CX chain
def prod_states(F, beta, torch):
    """(S, q, 2) complex128 single-qubit states u_k(b) = phi_b(theta_k) * exp(i theta_k/2 (2b - 1)), theta = beta F.  Equals the BSP statevector with the CX chain removed."""
    half = torch.as_tensor(beta * np.asarray(F), dtype=torch.float64, device="cuda") / 2.0
    c, s = torch.cos(half), torch.sin(half)
    e_m, e_p = torch.exp(-1j * half), torch.exp(1j * half)
    phi0 = (c * e_m - s * e_p) / np.sqrt(2.0); phi1 = (s * e_m + c * e_p) / np.sqrt(2.0)
    return torch.stack([phi0 * e_m, phi1 * e_p], dim=2)


def prod_logk(Ua, Ub, per_qubit=False, chunk=2000):
    """log K for the product kernel, K = prod_k |<u_k(a)|u_k(b)>|^2; (A, B) float64 numpy (or (q, A, B) per qubit)."""
    import torch
    A, q = Ua.shape[0], Ua.shape[1]
    out = np.empty((q, A, Ub.shape[0])) if per_qubit else np.empty((A, Ub.shape[0]))
    for a in range(0, A, chunk):
        tot = None
        for k in range(q):
            ov = Ua[a:a + chunk, k, :].conj() @ Ub[:, k, :].T
            lk = torch.log((ov.real ** 2 + ov.imag ** 2).clamp_min(1e-300))
            if per_qubit:
                out[k, a:a + chunk] = lk.cpu().numpy()
            tot = lk if tot is None else tot + lk
        if not per_qubit:
            out[a:a + chunk] = tot.cpu().numpy()
    return out


def prod_bloch(F, beta, torch):
    """(S, q, 3) float32 Bloch vectors of the product-state qubits; |<u_a|u_b>|^2 = (1 + n_a . n_b) / 2 for pure single-qubit states."""
    U = prod_states(F, beta, torch); c = U[:, :, 0].conj() * U[:, :, 1]
    return torch.stack([2 * c.real, 2 * c.imag, U[:, :, 0].abs() ** 2 - U[:, :, 1].abs() ** 2], dim=2).to(torch.float32)


class NCModel:
    def __init__(self, Ftr, ytr, beta, C):
        import torch
        from sklearn.svm import SVC
        self.beta = beta; self.torch = torch
        U = prod_states(Ftr, beta, torch)
        K = np.exp(prod_logk(U, U)); np.fill_diagonal(K, 1.0)
        svc = SVC(kernel="precomputed", C=C, class_weight="balanced").fit(K, ytr)
        sv = torch.as_tensor(svc.support_, device="cuda")
        self.Bsv = prod_bloch(Ftr[svc.support_], beta, torch)
        self.dual = torch.as_tensor(svc.dual_coef_[0], dtype=torch.float64, device="cuda"); self.b = float(svc.intercept_[0]); self.n_sv = len(svc.support_)

    def dec(self, Fm, chunk=2000):
        """Decision function through the Bloch-vector form of the product kernel (real float32 arithmetic, about 1e-6 relative; the complex form is only used for the training Gram)."""
        torch = self.torch
        B = prod_bloch(Fm, self.beta, torch); out = np.empty(len(Fm)); q = B.shape[1]
        for a in range(0, len(Fm), chunk):
            lk = None
            for k in range(q):
                g = torch.log(((1.0 + B[a:a + chunk, k, :] @ self.Bsv[:, k, :].T) * 0.5).clamp_min(1e-30))
                lk = g if lk is None else lk + g
            out[a:a + chunk] = (torch.exp(lk).to(torch.float64) @ self.dual + self.b).cpu().numpy()
        return out


# ------------------------------------------------------------------ qubit-level importance suite
def popcount(m, q):
    return np.array([bin(i).count("1") for i in range(1 << q)])


def importance_suite(decf, Fte, yte, med, q, sub_idx, n_perm=30, seed_perm=77):
    """Permutation importance (all test rows), occlusion (all test rows), Shapley of v(S) = AUC with absent qubits replaced by the training median
    (exact for q <= 12 on all test rows, sampled for q = 16 on the fixed subset).  decf maps a feature matrix to decision scores."""
    from math import factorial
    n = len(yte)
    a_all = auc(yte, decf(Fte))
    pi, pi_sd, occ = np.zeros(q), np.zeros(q), np.zeros(q)
    for k in range(q):
        vals = []
        rs = np.random.RandomState(100 + k)
        for _ in range(5):
            Fp = Fte.copy(); Fp[:, k] = Fp[rs.permutation(n), k]; vals.append(auc(yte, decf(Fp)))
        pi[k] = a_all - np.mean(vals); pi_sd[k] = np.std(vals)
        Fo = Fte.copy(); Fo[:, k] = med[k]; occ[k] = a_all - auc(yte, decf(Fo))
    rows = np.arange(n) if q <= 12 else sub_idx
    Fs, ys = Fte[rows], yte[rows]

    def v(mask):
        if mask == 0:
            Fm = np.tile(med, (len(rows), 1))
        else:
            Fm = Fs.copy()
            for k in range(q):
                if not (mask >> k) & 1:
                    Fm[:, k] = med[k]
        return auc(ys, decf(Fm))

    v_empty = v(0); full = (1 << q) - 1
    if q <= 12:
        vals = np.zeros(1 << q); vals[0] = v_empty
        for m in range(1, 1 << q):
            vals[m] = v(m)
        pc = popcount(vals, q); w = np.array([factorial(s) * factorial(q - s - 1) / factorial(q) for s in range(q)])
        shap = np.zeros(q); ms = np.arange(1 << q)
        for k in range(q):
            no = ms[(ms >> k) & 1 == 0]
            shap[k] = float((w[pc[no]] * (vals[no | (1 << k)] - vals[no])).sum())
        shap_se = np.zeros(q); v_full = float(vals[full])
    else:
        rs = np.random.RandomState(seed_perm); cache = {0: v_empty}
        def vc(m):
            if m not in cache:
                cache[m] = v(m)
            return cache[m]
        per = np.zeros((n_perm, q))
        for i in range(n_perm):
            perm = rs.permutation(q)
            for order in (perm, perm[::-1]):
                m = 0; prev = v_empty
                for k in order:
                    m |= 1 << int(k); cur = vc(m); per[i, k] += (cur - prev) / 2.0; prev = cur
        shap = per.mean(0); shap_se = per.std(0, ddof=1) / np.sqrt(n_perm); v_full = vc(full)
    return dict(auc_all=a_all, pi=pi.tolist(), pi_sd=pi_sd.tolist(), occ=occ.tolist(), shap=shap.tolist(), shap_se=shap_se.tolist(),
                shap_rows=int(len(rows)), v_empty=float(v_empty), v_full=float(v_full), shap_sum=float(shap.sum()))


# ------------------------------------------------------------------ metadata
def load_meta():
    m = np.load(f"{W8}/meta.npz", allow_pickle=True)
    return {k: m[k] for k in m.files}


def spearman(a, b):
    from scipy.stats import rankdata
    ra, rb = rankdata(a), rankdata(b)
    ra = ra - ra.mean(); rb = rb - rb.mean()
    den = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / den) if den > 0 else 0.0


def meta_matrix(meta, rows):
    race = meta["race"][rows]; view = meta["view"][rows]
    return dict(age=meta["age"][rows], sex_f=meta["sex_f"][rows].astype(float), portable=meta["portable"][rows].astype(float),
                white=(race == "white").astype(float), black=(race == "black").astype(float), hispanic=(race == "hispanic").astype(float),
                asian=(race == "asian").astype(float), other=(race == "other").astype(float), ap=(view == "AP").astype(float), pa=(view == "PA").astype(float))


def reference_models(meta, tr_idx, te):
    """Age-only, age+sex and all-metadata logistic regressions (no embeddings), fit on the training rows, scored on the test rows."""
    import pandas as pd
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler
    def frame(rows):
        return pd.DataFrame(dict(age=meta["age"][rows].astype(float), sex=meta["sex_f"][rows].astype(float), race=meta["race"][rows], view=meta["view"][rows],
                                 portable=meta["portable"][rows].astype(float)))
    return frame(tr_idx), frame(te), dict(
        age=lambda: make_pipeline(ColumnTransformer([("a", SplineTransformer(n_knots=5, degree=3, extrapolation="constant"), ["age"])]), StandardScaler(), LogisticRegression(C=1.0, max_iter=500)),
        age_sex=lambda: make_pipeline(ColumnTransformer([("a", SplineTransformer(n_knots=5, degree=3, extrapolation="constant"), ["age"]), ("s", "passthrough", ["sex"])]), StandardScaler(), LogisticRegression(C=1.0, max_iter=500)),
        meta_all=lambda: make_pipeline(ColumnTransformer([("a", SplineTransformer(n_knots=5, degree=3, extrapolation="constant"), ["age"]), ("s", "passthrough", ["sex", "portable"]),
                                                          ("c", OneHotEncoder(handle_unknown="ignore"), ["race", "view"])]), StandardScaler(with_mean=False), LogisticRegression(C=1.0, max_iter=500)))
