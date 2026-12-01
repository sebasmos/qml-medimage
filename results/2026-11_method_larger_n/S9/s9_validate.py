"""S9 task (d): (d1) exact references for the transfer-matrix (MPS, bond dimension 2) BSP kernel at q = 24 .. 128 and d = 768, 1152 (Qiskit Aer, gate-level circuit of
qve.core.make_bsp, independent of the closed form); (d2) Monte Carlo consistency at d = 768 and 1152 against longdouble (float128) and mpmath evaluations of the same transfer-matrix
product.  Random or synthetic angles and the training features of the S5 pools (aggregates only: max differences are written, no row-level data).  Resumable per stage.
  python s9_validate.py d1 | d2
"""
import os, sys, time, json
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, REPO); sys.path.insert(0, HERE)
import numpy as np
import s9_lib as L

OUT = os.path.join(HERE, "validation"); os.makedirs(OUT, exist_ok=True)


def circuit_pair(a, b, bsp):
    """Gate-level circuit U(b) then U(a)^dagger: P(all zeros) = |<psi(a)|psi(b)>|^2."""
    from qiskit import QuantumCircuit
    n = len(a); qc = QuantumCircuit(n)
    qc.compose(bsp.assign_parameters(list(map(float, b))), inplace=True)
    qc.compose(bsp.assign_parameters(list(map(float, a))).inverse(), inplace=True)
    return qc


def make_bsp(n):
    try:
        from qve.core import make_bsp as mb
        return mb(n)
    except Exception as e:                                   # identical copy of qve/core.py::make_bsp
        from qiskit import QuantumCircuit
        from qiskit.circuit import ParameterVector
        p = ParameterVector("p", n); qc = QuantumCircuit(n); qc.h(list(range(n)))
        for q in range(n):
            qc.rz(p[q], [q]); qc.ry(p[q], [q])
        for i in range(n - 1):
            qc.cx(i, i + 1)
        for q in range(n):
            qc.rz(p[q], [q])
        return qc


def aer_fidelity(a, b, method, sim_cache={}):
    from qiskit_aer import AerSimulator
    if method not in sim_cache:
        kw = dict(method="matrix_product_state" if method == "mps" else method)
        if method == "statevector":
            kw.update(precision="double")
        else:
            kw.update(matrix_product_state_truncation_threshold=1e-16)
        sim_cache[method] = AerSimulator(**kw)
    sim = sim_cache[method]
    n = len(a); bsp = make_bsp(n); qc = circuit_pair(a, b, bsp); qc.save_amplitudes_squared(params=[0])
    res = sim.run(qc, shots=1).result()                      # gates h, rz, ry, cx are native to Aer; no transpilation (it caps at 63 qubits)
    if not res.success:
        raise RuntimeError(str(res.status))
    return float(np.asarray(res.data(0)["amplitudes_squared"])[0])


def regimes(q, m, rs):
    """list of (name, A, B): uniform(-1,1)*beta for beta in 0.25, 1, 2 and scalings giving -ln K of about 0.5, 2, 6 (small-angle width 0.75 beta^2 |dx|^2)."""
    out = []
    for beta in (0.25, 1.0, 2.0):
        out.append((f"uniform_beta{beta}", rs.uniform(-1, 1, (m, q)) * beta, rs.uniform(-1, 1, (m, q)) * beta))
    for tgt in (0.5, 2.0, 6.0):
        s = np.sqrt(tgt / (0.5 * q)); out.append((f"lnK{tgt}", rs.uniform(-s, s, (m, q)), rs.uniform(-s, s, (m, q))))
    return out


def d1():
    import torch
    print("gpu", torch.cuda.get_device_name(0), flush=True)
    plan = [("statevector", 24, 20), ("statevector", 26, 12), ("statevector", 28, 8), ("mps", 24, 20), ("mps", 28, 20), ("mps", 32, 20), ("mps", 64, 20), ("mps", 128, 20),
            ("mps", 768, 6), ("mps", 1152, 4)]
    fn = f"{OUT}/D_exact_reference.json"; res = json.load(open(fn)) if os.path.exists(fn) else []
    done = {(r["method"], r["q"], r["regime"]) for r in res}
    rs = np.random.RandomState(9001)
    for method, q, m in plan:
        for name, A, B in regimes(q, m, rs):
            if (method, q, name) in done:
                continue
            t = time.time()
            try:
                Ktri = np.diag(L.mps_gram(A, B, 1.0))
                Kref = np.array([aer_fidelity(A[i], B[i], method) for i in range(m)])
            except Exception as e:
                res.append(dict(method=method, q=q, regime=name, pairs=m, error=f"{type(e).__name__}: {str(e)[:160]}")); print("FAILED", method, q, name, str(e)[:160], flush=True)
                json.dump(res, open(fn, "w"), indent=1); continue
            diff = np.abs(Ktri - Kref); big = Kref > 1e-12
            res.append(dict(method=method, q=q, regime=name, pairs=m, K_min=float(Kref.min()), K_max=float(Kref.max()), max_abs_diff=float(diff.max()),
                            max_rel_diff=float((diff[big] / Kref[big]).max()) if big.any() else None, seconds=round(time.time() - t, 1)))
            print(res[-1], flush=True); json.dump(res, open(fn, "w"), indent=1)


def tm_longdouble(xa, xb, dtype=np.longdouble):
    """Transfer-matrix product (the closed form of RUNBOOK_S7) in longdouble / clongdouble, vectorised over pairs; xa, xb float64 (P, d) angles; returns |<a|b>|^2."""
    ld, cl = np.longdouble, np.clongdouble
    r2 = np.sqrt(ld(2)); P, d = xa.shape
    def piece(x):
        h = x.astype(ld) / 2; c, s = np.cos(h), np.sin(h); em = np.exp(-1j * h).astype(cl) if False else (np.cos(h) - 1j * np.sin(h)).astype(cl)
        ep = np.conj(em); return (c * em - s * ep) / r2, (s * em + c * ep) / r2, em
    pa0, pa1, za = piece(xa); pb0, pb1, zb = piece(xb)
    v0 = np.ones(P, dtype=cl); v1 = np.zeros(P, dtype=cl)
    for i in range(d):
        w0 = np.conj(pa0[:, i]) * pb0[:, i]; w1 = np.conj(pa1[:, i]) * pb1[:, i]; u = np.conj(za[:, i]) * zb[:, i]
        t0 = v0 * w0 + v1 * w1; t1 = v0 * w1 + v1 * w0; v0 = u * t0; v1 = np.conj(u) * t1
    o = v0 + v1
    return (o.real * o.real + o.imag * o.imag)


def tm_mpmath(xa, xb, dps=60):
    import mpmath as mp
    mp.mp.dps = dps; out = []
    r2 = mp.sqrt(2)
    for a, b in zip(xa, xb):
        v0, v1 = mp.mpc(1), mp.mpc(0)
        for x, y in zip(a, b):
            def piece(t):
                h = mp.mpf(float(t)) / 2; c, s = mp.cos(h), mp.sin(h); em = mp.mpc(mp.cos(h), -mp.sin(h)); ep = mp.conj(em)
                return (c * em - s * ep) / r2, (s * em + c * ep) / r2, em
            a0, a1, za = piece(x); b0, b1, zb = piece(y)
            w0 = mp.conj(a0) * b0; w1 = mp.conj(a1) * b1; u = mp.conj(za) * zb
            t0 = v0 * w0 + v1 * w1; t1 = v0 * w1 + v1 * w0; v0 = u * t0; v1 = mp.conj(u) * t1
        o = v0 + v1; out.append(abs(o) ** 2)
    return out


def d2():
    import torch
    rs = np.random.RandomState(9002); rows = []
    fn = f"{OUT}/D_highprec.json"
    for enc, d in (("rad-dino", 768), ("medsiglip", 1152)):
        p = np.load(f"{L.WORK}/pool_{enc}.npz"); s = np.load(f"{L.WORK}/split.npz")
        X = p["X"].astype(np.float64)[s["train_pool"][:3000]]
        F, _ = L.rich_features(X, X[:5], d); F = np.asarray(F, float); gs = 1.0 / (d * F.var())
        sets = []
        for gf in (1.0, 100.0):
            sets.append((f"{enc}_features_gf{gf}", F[:128] * np.sqrt(gf / 0.75) * np.sqrt(gs), F[128:256] * np.sqrt(gf / 0.75) * np.sqrt(gs)))
        for tgt in (2.0, 10.0):
            sd = np.sqrt(tgt / (0.75 * 2 * d)); sets.append((f"synthetic_gaussian_lnK{tgt}_d{d}", rs.randn(128, d) * sd, rs.randn(128, d) * sd))
        for name, A, B in sets:
            t = time.time(); Kt = L.mps_gram(A, B, 1.0)
            ii = rs.randint(0, 128, 2000); jj = rs.randint(0, 128, 2000)
            Kt_p = Kt[ii, jj]; Kld = tm_longdouble(A[ii], B[jj]).astype(np.longdouble)
            dabs = np.abs(Kt_p.astype(np.longdouble) - Kld); ok = Kld > 1e-300
            mp_pairs = 12; Kmp = tm_mpmath(A[ii[:mp_pairs]], B[jj[:mp_pairs]])
            import mpmath as mp
            d_tri_mp = [abs(mp.mpf(float(Kt_p[k])) - Kmp[k]) for k in range(mp_pairs)]; d_ld_mp = [abs(mp.mpf(str(Kld[k])) - Kmp[k]) for k in range(mp_pairs)]
            rel_tri_mp = [d_tri_mp[k] / Kmp[k] for k in range(mp_pairs) if Kmp[k] > 1e-300]
            rows.append(dict(set=name, d=d, pairs=2000, K_min=float(Kld.min()), K_max=float(Kld.max()), max_abs_triton_vs_float128=float(dabs.max()),
                             max_rel_triton_vs_float128=float((dabs[ok] / Kld[ok]).max()) if ok.any() else None, mp_pairs=mp_pairs, max_abs_triton_vs_mpmath=float(max(d_tri_mp)),
                             max_rel_triton_vs_mpmath=float(max(rel_tri_mp)) if rel_tri_mp else None, max_abs_float128_vs_mpmath=float(max(d_ld_mp)), seconds=round(time.time() - t, 1)))
            print(rows[-1], flush=True); json.dump(rows, open(fn, "w"), indent=1)


if __name__ == "__main__":
    {"d1": d1, "d2": d2}[sys.argv[1]]()
