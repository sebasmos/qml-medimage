#!/usr/bin/env python
"""S9b GPU stages (see RUNBOOK_S9b.md): R random-rotation control, N label-permutation null, X precision check (complex128 against the S8 complex64 scores).
  python s9b_run.py worker | list | one <stage> <enc> <q> <N> <d>
S8 code is imported unchanged from the parent folder.  Aggregates go to parts/ (committed); nothing patient-level is written here."""
import json, os, sys, time, warnings
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); PAR = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, PAR); sys.path.insert(0, os.path.abspath(os.path.join(PAR, "..", "..")))
import s5_lib as L5
import s8_lib as L
import s8_run as R8
warnings.filterwarnings("ignore")
R8.PARTS = os.path.join(HERE, "parts"); R8.CLAIMS = os.path.join(L.W8, "s9b_claims")
PARTS, CLAIMS = R8.PARTS, R8.CLAIMS
ENCS = R8.ENCS; QS = R8.QS; NS = R8.NS; DRAWS = R8.DRAWS; NPERM = 4
tid = R8.tid


def tasks():
    out = [("X", enc, q, N, 0) for enc in ENCS for q in (16, 12) for N in (2000, 8000)]
    for N in reversed(NS):
        for q in reversed(QS):
            for stage in ("N", "R"):
                for enc in ENCS:
                    for d in range(DRAWS):
                        out.append((stage, enc, q, N, d))
    return out


def rot_matrix(q, d):
    rs = np.random.RandomState(9000 + 100 * q + d)
    Q, Rm = np.linalg.qr(rs.randn(q, q))
    return Q * np.sign(np.diag(Rm))[None, :]


def prep(X, tr_idx, te, q, Q):
    """S8 feature pipeline (StandardScaler, PCA(q) full SVD seed 0, MinMax [-1, 1] on the training rows) with an orthogonal Q applied to the PCA scores."""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler, MinMaxScaler
    ss = StandardScaler().fit(X[tr_idx]); a = ss.transform(X[tr_idx]); b = ss.transform(X[te])
    pca = PCA(n_components=q, svd_solver="full", random_state=0).fit(a)
    Ztr, Zte = pca.transform(a) @ Q, pca.transform(b) @ Q
    mm = MinMaxScaler(feature_range=(-1, 1)).fit(Ztr)
    return np.asarray(mm.transform(Ztr), float), np.asarray(mm.transform(Zte), float)


def pi_occ(decf, Fte, yte, med, q, a_all):
    """Permutation importance (5 within-test shuffles, seeds 100 + k as S8) and occlusion by training-median replacement."""
    n = len(yte); pi = np.zeros(q); occ = np.zeros(q)
    for k in range(q):
        rs = np.random.RandomState(100 + k); vals = []
        for _ in range(5):
            Fp = Fte.copy(); Fp[:, k] = Fp[rs.permutation(n), k]; vals.append(L.auc(yte, decf(Fp)))
        pi[k] = a_all - np.mean(vals)
        Fo = Fte.copy(); Fo[:, k] = med[k]; occ[k] = a_all - L.auc(yte, decf(Fo))
    return pi, occ


def hypers(enc, q, N, d, Ftr):
    hy = L.s5_hyper(enc, q, N, d)
    beta, Cq = hy["quantum_tuned"]["h"]["beta"], hy["quantum_tuned"]["h"]["C"]
    gf, Cr = hy["rbf_tuned"]["h"]["gamma_factor"], hy["rbf_tuned"]["h"]["C"]
    return hy, beta, Cq, gf, Cr, gf / (q * Ftr.var())


def run_R(enc, q, N, d):
    import torch
    t0 = time.time(); S = R8.setup(enc, q, N, d); ytr, yte = S["ytr"], S["yte"]
    gate_id = float(np.abs(prep(S["X"], S["tr_idx"], S["te"], q, np.eye(q))[0] - S["Ftr"]).max())
    assert gate_id < 1e-9, f"identity rotation does not reproduce S8 features: {gate_id}"
    Q = rot_matrix(q, d); Ftr, Fte = prep(S["X"], S["tr_idx"], S["te"], q, Q); med = np.median(Ftr, axis=0)
    hy, beta, Cq, gf, Cr, gam = hypers(enc, q, N, d, Ftr)
    qm = L.QModel(Ftr, ytr, beta, Cq); rm = L.RModel(Ftr, ytr, gam, Cr)
    dq, dr = qm.dec(Fte), rm.dec(Fte)
    A = dict(quantum=L.auc(yte, dq), rbf=L.auc(yte, dr)); A_s8 = dict(quantum=hy["quantum_tuned"]["auc"], rbf=hy["rbf_tuned"]["auc"])
    imp = {}
    for name, m in (("quantum", qm), ("rbf", rm)):
        imp[name] = L.importance_suite(m.dec, Fte, yte, med, q, S["sub"]); torch.cuda.empty_cache()
    meta = L.load_meta(); Mte = L.meta_matrix(meta, S["te"]); age = Mte["age"]
    comp = dict(rho_age=[L.spearman(Fte[:, k], age) for k in range(q)], r_ap=[R8.bin_corr(Fte[:, k], Mte["ap"]) for k in range(q)],
                r_portable=[R8.bin_corr(Fte[:, k], Mte["portable"]) for k in range(q)], var=[float(Fte[:, k].var()) for k in range(q)])
    row = dict(stage="R", enc=enc, q=q, N=N, d=d, beta=beta, auc=A, auc_s8=A_s8, gate_identity=gate_id, imp=imp, comp=comp,
               rho_dec_age=dict(quantum=L.spearman(dq, age), rbf=L.spearman(dr, age)), n_sv=dict(quantum=qm.n_sv, rbf=rm.n_sv), prec=str(qm.cdt), sec=round(time.time() - t0, 1))
    json.dump(row, open(f"{PARTS}/{tid(('R', enc, q, N, d))}.json", "w"))
    print(f"done R {enc} q={q} N={N} d={d} in {time.time()-t0:.0f}s auc rot q/r={A['quantum']:.4f}/{A['rbf']:.4f} (S8 {A_s8['quantum']:.4f}/{A_s8['rbf']:.4f})", flush=True)


def run_N(enc, q, N, d):
    import torch
    t0 = time.time(); S = R8.setup(enc, q, N, d); Ftr, Fte, ytr, yte, med = S["Ftr"], S["Fte"], S["ytr"], S["yte"], S["med"]
    hy, beta, Cq, gf, Cr, gam = hypers(enc, q, N, d, Ftr)
    meta = L.load_meta(); age = L.meta_matrix(meta, S["te"])["age"]
    rho_comp = [L.spearman(Fte[:, k], age) for k in range(q)]; fits = []
    for p in range(NPERM):
        rs = np.random.RandomState(70000 + 1000 * d + 10 * p + q); yp = ytr[rs.permutation(len(ytr))]
        assert yp.sum() == ytr.sum()
        qm = L.QModel(Ftr, yp, beta, Cq); rm = L.RModel(Ftr, yp, gam, Cr); one = dict(p=p, n_sv=dict(quantum=qm.n_sv, rbf=rm.n_sv))
        for name, m in (("quantum", qm), ("rbf", rm)):
            dec = m.dec(Fte); a = L.auc(yte, dec); pi, occ = pi_occ(m.dec, Fte, yte, med, q, a)
            one[name] = dict(auc=a, pi=pi.tolist(), occ=occ.tolist(), rho_dec_age=L.spearman(dec, age), top_pi=int(np.argmax(pi)), top_occ=int(np.argmax(occ)))
        fits.append(one); del qm, rm; torch.cuda.empty_cache()
    row = dict(stage="N", enc=enc, q=q, N=N, d=d, beta=beta, rho_age_comp=rho_comp, fits=fits, prec=str(L.cdt()), sec=round(time.time() - t0, 1))
    json.dump(row, open(f"{PARTS}/{tid(('N', enc, q, N, d))}.json", "w"))
    print(f"done N {enc} q={q} N={N} d={d} in {time.time()-t0:.0f}s null auc q = " + " ".join(f"{f['quantum']['auc']:.3f}" for f in fits), flush=True)


def run_X(enc, q, N, d):
    import torch
    t0 = time.time(); old = os.environ.get("S8_PREC"); os.environ["S8_PREC"] = "c128"
    try:
        S = R8.setup(enc, q, N, d); Ftr, Fte, ytr, yte = S["Ftr"], S["Fte"], S["ytr"], S["yte"]
        hy, beta, Cq, gf, Cr, gam = hypers(enc, q, N, d, Ftr)
        qm = L.QModel(Ftr, ytr, beta, Cq); d128 = qm.dec(Fte); prec = str(qm.cdt)
    finally:
        if old is None: os.environ.pop("S8_PREC", None)
        else: os.environ["S8_PREC"] = old
    st = np.load(f"{L.W8}/scores/F_{enc}_{q}_{N}_{d}.npz"); d64, dr = st["dq"], st["dr"]
    auc128, auc64 = L.auc(yte, d128), L.auc(yte, d64); a5 = hy["quantum_tuned"]["auc"]
    s64, s128 = (d64 > 0) != (dr > 0), (d128 > 0) != (dr > 0)
    row = dict(stage="X", enc=enc, q=q, N=N, d=d, prec_x=prec, auc_c128=auc128, auc_c64=auc64, auc_s5=a5, auc_diff=auc128 - auc64, gate_c128_vs_s5=abs(auc128 - a5),
               sign_flip_share=float(((d128 > 0) != (d64 > 0)).mean()), max_abs_dec_diff=float(np.abs(d128 - d64).max()), dec_sd=float(d64.std()),
               corr=float(np.corrcoef(d128, d64)[0, 1]), set_c64=int(s64.sum()), set_c128=int(s128.sum()), set_overlap=int((s64 & s128).sum()), sec=round(time.time() - t0, 1))
    json.dump(row, open(f"{PARTS}/{tid(('X', enc, q, N, d))}.json", "w"))
    print(f"done X {enc} q={q} N={N}: auc diff {row['auc_diff']:+.2e} sign flips {row['sign_flip_share']:.4f} max dec diff {row['max_abs_dec_diff']:.2e}", flush=True)


def run_task(t):
    import torch, gc
    gc.collect(); torch.cuda.empty_cache()
    st, enc, q, N, d = t
    {"R": run_R, "N": run_N, "X": run_X}[st](enc, q, N, d)
    gc.collect(); torch.cuda.empty_cache()


def worker():
    import torch
    os.environ["S8_PREC"] = "c64"                                  # as S8 on L40S (paired comparison); stage X overrides to c128 inside the task
    free_gb = torch.cuda.mem_get_info()[0] / 1e9; t_start = time.time(); budget = float(os.environ.get("S9B_BUDGET_MIN", "92")) * 60
    print(f"worker job={os.environ.get('SLURM_JOB_ID')} gpu={torch.cuda.get_device_name(0)} free_gb={free_gb:.0f} budget_min={budget/60:.0f}", flush=True)
    os.makedirs(PARTS, exist_ok=True)
    while time.time() - t_start < budget:
        did = False
        free_gb = torch.cuda.mem_get_info()[0] / 1e9
        for t in tasks():
            need = 4 + t[3] * 65536 * 16 * (2.6 if t[0] == "X" else 2.2) / 1e9 if t[2] == 16 else 0
            if free_gb < need:
                continue
            if R8.claim(t):
                try:
                    try:
                        run_task(t)
                    except RuntimeError as e:
                        if "out of memory" not in str(e): raise
                        import gc; gc.collect(); torch.cuda.empty_cache(); run_task(t)
                except Exception as e:
                    import traceback
                    print(f"FAILED {tid(t)}: {type(e).__name__} {str(e)[:300]}", flush=True); traceback.print_exc()
                    open(f"{CLAIMS}/{tid(t)}.failed", "w").write(f"{type(e).__name__} {str(e)[:300]}"); torch.cuda.empty_cache()
                did = True
                break
        if not did:
            print("no claimable task left", flush=True); return
    print("budget used, exiting for the chain to continue", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "list":
        print(len(tasks()), "tasks")
    elif sys.argv[1] == "one":
        os.environ["S8_PREC"] = "c64"; os.makedirs(PARTS, exist_ok=True)
        run_task((sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])))
    else:
        worker()
