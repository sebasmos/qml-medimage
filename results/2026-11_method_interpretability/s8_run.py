#!/usr/bin/env python
"""S8 (interpretability of the insurance prediction): resumable worker.  See RUNBOOK_S8.md.
  python s8_run.py worker | list | one <stage> <enc> <q> <N> <d>
Stages: F (fidelity + classical models, importances, metadata links, entanglement, spectra), P (explicit Pauli feature map, ablations, noCX product kernel),
T (factorisation test of the fidelity kernel).  Aggregates go to parts/ (committed); per-row scores stay in ~/orcd/pool/s8_interp/scores (PhysioNet DUA)."""
import json, os, subprocess, sys, time, warnings
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, REPO); sys.path.insert(0, HERE)
import s5_lib as L5
import s8_lib as L
from qve.process import data_prepare_cv
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")

PARTS = os.path.join(HERE, "parts"); CLAIMS = os.path.join(L.W8, "claims"); SCORES = os.path.join(L.W8, "scores")
ENCS = ["rad-dino", "medsiglip"]; QS = [8, 12, 16]; NS = [2000, 8000]; DRAWS = 5
C_GRID = [0.1, 0.3, 1, 3, 10, 30, 100]; BETA_GRID = [0.25, 0.5, 1.0, 2.0]
LR_GRID = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0]
PQK_G = [0.1, 0.3, 1, 3]; PQK_C = [0.1, 0.3, 1, 3, 10]
N_TUNE_MAX = 4000; GATE = 5e-4


def tasks():
    out = [("T", enc, 8, 2000, 0) for enc in ENCS]
    for N in reversed(NS):
        for q in reversed(QS):
            for stage in ("F", "P"):
                for enc in ENCS:
                    for d in range(DRAWS):
                        out.append((stage, enc, q, N, d))
    return out


def tid(t):
    return "_".join(str(x) for x in t)


def _pid_alive(pid):
    try:
        os.kill(pid, 0); return True
    except OSError:
        return False


def claim(t):
    """Claim file content = SLURM job id (as in S5); a sidecar .pid tells apart the two worker processes that share one job."""
    os.makedirs(CLAIMS, exist_ok=True); os.makedirs(PARTS, exist_ok=True)
    if os.path.exists(f"{PARTS}/{tid(t)}.json"):
        return False
    p = f"{CLAIMS}/{tid(t)}"
    if os.path.exists(p + ".failed"):
        return False
    me = os.environ.get("SLURM_JOB_ID", "0"); mypid = os.getpid()
    try:
        fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, me.encode()); os.close(fd); open(p + ".pid", "w").write(str(mypid)); return True
    except FileExistsError:
        try:
            owner = open(p).read().strip()
        except Exception:
            return False
        alive = owner != "0" and subprocess.run(["squeue", "-h", "-j", owner], capture_output=True, text=True).stdout.strip() != ""
        if not alive:
            open(p, "w").write(me); open(p + ".pid", "w").write(str(mypid)); return True
        if owner == me:
            try:
                pid = int(open(p + ".pid").read().strip())
            except Exception:
                pid = None
            if pid == mypid:
                return True
            if pid is None or not _pid_alive(pid):
                open(p + ".pid", "w").write(str(mypid)); return True
        return False


def setup(enc, q, N, d):
    X, y, trp, te = L5.load(enc, "ins")
    tr_idx = np.random.RandomState(1000 + d).permutation(trp)[:N]
    Ftr, Fte = data_prepare_cv(q, X[tr_idx], X[te], fix_leakage=True, pi_angles=False)
    Ftr, Fte = np.asarray(Ftr, float), np.asarray(Fte, float)
    ytr, yte = y[tr_idx], y[te]
    nt = min(N, N_TUNE_MAX)
    folds = list(StratifiedKFold(3, shuffle=True, random_state=d).split(Ftr[:nt], ytr[:nt]))
    rs = np.random.RandomState(8); pos, neg = np.where(yte == 1)[0], np.where(yte == 0)[0]; npos = int(round(2000 * yte.mean()))
    sub = np.sort(np.concatenate([rs.choice(pos, npos, replace=False), rs.choice(neg, 2000 - npos, replace=False)]))
    return dict(X=X, y=y, tr_idx=tr_idx, te=te, Ftr=Ftr, Fte=Fte, ytr=ytr, yte=yte, nt=nt, folds=folds, sub=sub, med=np.median(Ftr, axis=0))


def cv_kernel(K, y, folds, Cs):
    s = {C: [] for C in Cs}
    for tr, va in folds:
        Ktr = K[np.ix_(tr, tr)]; Kva = K[np.ix_(va, tr)]
        for C in Cs:
            c = SVC(kernel="precomputed", C=C, class_weight="balanced").fit(Ktr, y[tr])
            s[C].append(roc_auc_score(y[va], c.decision_function(Kva)))
    return {C: float(np.mean(v)) for C, v in s.items()}


def bin_corr(a, b):
    a = a - a.mean(); b = b - b.mean(); den = np.sqrt((a ** 2).sum() * (b ** 2).sum())
    return float((a * b).sum() / den) if den > 0 else 0.0


def run_F(enc, q, N, d):
    import torch
    from sklearn.decomposition import PCA
    t0 = time.time(); S = setup(enc, q, N, d); Ftr, Fte, ytr, yte = S["Ftr"], S["Fte"], S["ytr"], S["yte"]
    hy = L.s5_hyper(enc, q, N, d)
    beta, Cq = hy["quantum_tuned"]["h"]["beta"], hy["quantum_tuned"]["h"]["C"]
    gf, Cr = hy["rbf_tuned"]["h"]["gamma_factor"], hy["rbf_tuned"]["h"]["C"]; Cl = hy["logreg_q_tuned"]["h"]["C"]
    gam = gf / (q * Ftr.var())
    qm = QM = L.QModel(Ftr, ytr, beta, Cq, keep_gram=True); rm = L.RModel(Ftr, ytr, gam, Cr, keep_gram=True); lm = L.LRModel(Ftr, ytr, Cl)
    dq, dr, dl = qm.dec(Fte), rm.dec(Fte), lm.dec(Fte)
    A = dict(quantum=L.auc(yte, dq), rbf=L.auc(yte, dr), lr=L.auc(yte, dl))
    A5 = dict(quantum=hy["quantum_tuned"]["auc"], rbf=hy["rbf_tuned"]["auc"], lr=hy["logreg_q_tuned"]["auc"])
    gate = {k: abs(A[k] - A5[k]) for k in A}
    meta = L.load_meta(); Mte = L.meta_matrix(meta, S["te"])
    # reference models without embeddings
    dtr, dte, mk = L.reference_models(meta, S["tr_idx"], S["te"]); dref = {}
    for name, f in mk.items():
        dref[name] = f().fit(dtr, ytr).decision_function(dte)
    A.update({f"ref_{k}": L.auc(yte, v) for k, v in dref.items()})
    age = Mte["age"]; strata = {}
    for nm, m in (("lt65", age < 65), ("ge65", age >= 65)):
        yy = yte[m]
        strata[nm] = dict(n=int(m.sum()), private=float(yy.mean()), **({k: L.auc(yy, v[m]) for k, v in dict(quantum=dq, rbf=dr, lr=dl, ref_age=dref["age"]).items()} if 0 < yy.sum() < len(yy) else {}))
    # importances
    imp = {}
    for name, mdl in (("quantum", qm), ("rbf", rm), ("lr", lm)):
        imp[name] = L.importance_suite(mdl.dec, Fte, yte, S["med"], q, S["sub"]); torch.cuda.empty_cache()
    # entanglement across the middle cut and Schmidt spectrum of the encoded test states
    Ft = torch.as_tensor(beta * Fte, dtype=torch.float64, device="cuda"); ent, top3 = [], []
    for a in range(0, len(Fte), 1200):
        p = L5._gpu_sv(Ft[a:a + 1200], torch, torch.complex128); e, tp = L.mid_cut(p, q); ent.append(e); top3.append(tp); del p
    ent, top3 = np.concatenate(ent), np.concatenate(top3)
    # components versus metadata
    evr = PCA(n_components=q, svd_solver="full", random_state=0).fit(StandardScaler().fit_transform(S["X"][S["tr_idx"]])).explained_variance_ratio_
    comp = dict(evr=evr.tolist(), rho_age=[L.spearman(Fte[:, k], age) for k in range(q)])
    for nm in ("sex_f", "white", "black", "hispanic", "asian", "other", "ap", "portable"):
        comp["r_" + nm] = [bin_corr(Fte[:, k], Mte[nm]) for k in range(q)]
    comp["r_label"] = [bin_corr(Fte[:, k], yte.astype(float)) for k in range(q)]
    row = dict(stage="F", enc=enc, q=q, N=N, d=d, beta=beta, Cq=Cq, gamma_factor=gf, Cr=Cr, Cl=Cl, auc=A, auc_s5=A5, gate=gate, gate_ok=bool(max(gate.values()) <= GATE),
               n_sv=dict(quantum=qm.n_sv, rbf=rm.n_sv), imp=imp, comp=comp, strata=strata, rho_dec_age=dict(quantum=L.spearman(dq, age), rbf=L.spearman(dr, age), lr=L.spearman(dl, age)),
               ent=dict(mean=float(ent.mean()), q05=float(np.quantile(ent, .05)), q25=float(np.quantile(ent, .25)), q50=float(np.median(ent)), q75=float(np.quantile(ent, .75)), q95=float(np.quantile(ent, .95)),
                        max=float(ent.max()), rank2_share=float((top3[:, 1] > 1e-8).mean()), max_third_weight=float(top3[:, 2].max())),
               spec=dict(quantum=qm.spec, rbf=rm.spec), prec=str(qm.cdt), sec=round(time.time() - t0, 1))
    os.makedirs(SCORES, exist_ok=True)
    np.savez(f"{SCORES}/{tid(('F', enc, q, N, d))}.npz", dq=dq, dr=dr, dl=dl, ent=ent, **{"ref_" + k: v for k, v in dref.items()})
    json.dump(row, open(f"{PARTS}/{tid(('F', enc, q, N, d))}.json", "w"))
    print(f"done F {enc} q={q} N={N} d={d} in {time.time()-t0:.0f}s auc q/r/l/age={A['quantum']:.4f}/{A['rbf']:.4f}/{A['lr']:.4f}/{A['ref_age']:.4f} gate={max(gate.values()):.1e}", flush=True)


def run_P(enc, q, N, d):
    import torch
    t0 = time.time(); S = setup(enc, q, N, d); Ftr, Fte, ytr, yte, folds, nt = S["Ftr"], S["Fte"], S["ytr"], S["yte"], S["folds"], S["nt"]
    hy = L.s5_hyper(enc, q, N, d); beta = hy["quantum_tuned"]["h"]["beta"]
    # Pauli features of the S5-tuned encoding
    PF = []
    for F in (Ftr, Fte):
        out = []
        for a in range(0, len(F), 3000):
            out.append(L.pauli_features(L5.gpu_statevectors(F[a:a + 3000], beta), q))
        PF.append(np.concatenate(out))
    Ptr, Pte = PF; torch.cuda.empty_cache()
    from pqk_mps import pqk_bloch_mps
    gate_mps = float(np.abs(Ptr[:300, :3 * q] - pqk_bloch_mps(beta * Ftr[:300])).max())
    cols = L.pauli_columns(q); ctype = np.array([t for _, t in cols]); cq = L.col_qubits(q)
    single = np.where(ctype < 3)[0]; pair = np.where(ctype >= 3)[0]; allc = np.arange(len(cols))
    res, dec, fits = {}, {}, {}
    for name, ix in (("lr_all", allc), ("lr_single", single), ("lr_pair", pair)):
        pipe = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=500))
        g = GridSearchCV(pipe, {"logisticregression__C": LR_GRID}, scoring="roc_auc", cv=folds, n_jobs=1, refit=False).fit(Ptr[:nt][:, ix], ytr[:nt])
        Cb = g.best_params_["logisticregression__C"]; pipe.set_params(logisticregression__C=Cb).fit(Ptr[:, ix], ytr)
        dec[name] = pipe.decision_function(Pte[:, ix]); res[name] = dict(C=Cb, cv_auc=float(g.best_score_), auc=L.auc(yte, dec[name])); fits[name] = (pipe, ix)
    # importance of the all-feature model
    pipe, _ = fits["lr_all"]; w = np.abs(pipe[-1].coef_[0]); tot = w.sum()
    type_share = [float(w[ctype == t].sum() / tot) for t in range(12)]
    qubit_share = np.zeros(q)
    for c, qs in enumerate(cq):
        for k in qs:
            qubit_share[k] += w[c] / len(qs) / tot
    base = res["lr_all"]["auc"]; rs = np.random.RandomState(200)
    def group_pi(cs):
        v = []
        for _ in range(5):
            Pp = Pte.copy(); pm = rs.permutation(len(Pte)); Pp[:, cs] = Pte[pm][:, cs]; v.append(L.auc(yte, pipe.decision_function(Pp)))
        return float(base - np.mean(v))
    qubit_pi = [group_pi([c for c, qs in enumerate(cq) if k in qs]) for k in range(q)]
    type_pi = [group_pi(list(np.where(ctype == t)[0])) for t in range(12)]
    # Gaussian projected kernel on the same features
    sc = StandardScaler().fit(Ptr); Ztr, Zte = sc.transform(Ptr), sc.transform(Pte); dfe = Ztr.shape[1]; cv = {}
    for gf in PQK_G:
        for C in PQK_C:
            s = []
            for tr, va in folds:
                m = SVC(kernel="rbf", gamma=gf / dfe, C=C, class_weight="balanced").fit(Ztr[:nt][tr], ytr[:nt][tr]); s.append(roc_auc_score(ytr[:nt][va], m.decision_function(Ztr[:nt][va])))
            cv[(gf, C)] = float(np.mean(s))
    bp = max(cv, key=lambda k: (cv[k], -PQK_G.index(k[0]), -PQK_C.index(k[1])))
    m = SVC(kernel="rbf", gamma=bp[0] / dfe, C=bp[1], class_weight="balanced").fit(Ztr, ytr); dec["pqk_rbf"] = m.decision_function(Zte)
    res["pqk_rbf"] = dict(gf=bp[0], C=bp[1], cv_auc=cv[bp], auc=L.auc(yte, dec["pqk_rbf"]))
    del Ptr, Pte, Ztr, Zte
    # noCX product-state variant: tuned on the same folds and grid, exact per-qubit log-kernel attribution, AUC attribution
    cvq = {}
    for b in BETA_GRID:
        U = L.prod_states(Ftr[:nt], b, torch); K = np.exp(L.prod_logk(U, U)); np.fill_diagonal(K, 1.0); del U
        for C, s in cv_kernel(K, ytr[:nt], folds, C_GRID).items():
            cvq[(b, C)] = s
    bq = max(cvq, key=lambda k: (cvq[k], -BETA_GRID.index(k[0]), -C_GRID.index(k[1])))
    nc = L.NCModel(Ftr, ytr, bq[0], bq[1]); dec["nocx"] = nc.dec(Fte)
    res["nocx"] = dict(beta=bq[0], C=bq[1], cv_auc=cvq[bq], auc=L.auc(yte, dec["nocx"]), n_sv=nc.n_sv)
    sel = np.random.RandomState(5).choice(len(Ftr), 2000, replace=False); U = L.prod_states(Ftr[sel], bq[0], torch)
    lk = L.prod_logk(U, U, per_qubit=True); off = ~np.eye(2000, dtype=bool); negl = np.array([(-lk[k][off]).mean() for k in range(q)]); del lk, U
    nc_imp = L.importance_suite(nc.dec, Fte, yte, S["med"], q, S["sub"])
    row = dict(stage="P", enc=enc, q=q, N=N, d=d, beta=beta, res=res, gate_pauli_vs_mps=gate_mps, n_features=dict(all=len(allc), single=len(single), pair=len(pair)),
               type_names=L.TYPES, coef_type_share=type_share, coef_qubit_share=qubit_share.tolist(), coef_single_share=float(w[single].sum() / tot),
               perm_qubit_pi=qubit_pi, perm_type_pi=type_pi, nocx_negl_share=(negl / negl.sum()).tolist(), nocx_imp=nc_imp, sec=round(time.time() - t0, 1))
    np.savez(f"{SCORES}/{tid(('P', enc, q, N, d))}.npz", **dec)
    json.dump(row, open(f"{PARTS}/{tid(('P', enc, q, N, d))}.json", "w"))
    print(f"done P {enc} q={q} N={N} d={d} in {time.time()-t0:.0f}s all/single/pair/pqk/nocx={res['lr_all']['auc']:.4f}/{res['lr_single']['auc']:.4f}/{res['lr_pair']['auc']:.4f}/{res['pqk_rbf']['auc']:.4f}/{res['nocx']['auc']:.4f} mps_gate={gate_mps:.1e}", flush=True)


def run_T(enc):
    import torch
    t0 = time.time(); q = 8; S = setup(enc, q, 2000, 0); F = S["Fte"]; n = 2000; rs = np.random.RandomState(9)
    ia, ib, ic, id_ = (rs.randint(0, len(F), n) for _ in range(4))
    sp = rs.rand(n, q) < 0.5
    for i in range(n):
        while sp[i].all() or not sp[i].any():
            sp[i] = rs.rand(q) < 0.5
    a, a2, b, b2 = F[ia], F[ib], F[ic], F[id_]
    x1, x2, x3, x4 = np.where(sp, a, a2), np.where(sp, b, b2), np.where(sp, a2, a), np.where(sp, b2, b)
    def k_ent(U, V, beta):
        pu = L5._gpu_sv(torch.as_tensor(beta * U, device="cuda"), torch, torch.complex128); pv = L5._gpu_sv(torch.as_tensor(beta * V, device="cuda"), torch, torch.complex128)
        ov = (pu.conj() * pv).sum(1); return (ov.real ** 2 + ov.imag ** 2).cpu().numpy()
    def k_nc(U, V, beta):
        pu, pv = L.prod_states(U, beta, torch), L.prod_states(V, beta, torch); ov = (pu.conj() * pv).sum(-1)
        return torch.exp(torch.log((ov.real ** 2 + ov.imag ** 2).clamp_min(1e-300)).sum(1)).cpu().numpy()
    out = {}
    for beta in (0.5, 1.0, 2.0):
        for nm, kf in (("entangled", k_ent), ("nocx", k_nc)):
            Lh = kf(a, b, beta) * kf(a2, b2, beta); Rh = kf(x1, x2, beta) * kf(x3, x4, beta); mx = np.maximum(Lh, Rh); ok = mx > 1e-12
            rel = np.abs(Lh - Rh)[ok] / mx[ok]
            out[f"{nm}_beta{beta}"] = dict(n=int(ok.sum()), max=float(rel.max()), q99=float(np.quantile(rel, .99)), median=float(np.median(rel)), share_above_1e6=float((rel > 1e-6).mean()))
    json.dump(dict(stage="T", enc=enc, q=q, res=out), open(f"{PARTS}/{tid(('T', enc, 8, 2000, 0))}.json", "w"))
    print(f"done T {enc} in {time.time()-t0:.0f}s: " + " ".join(f"{k}:max={v['max']:.2e}" for k, v in out.items()), flush=True)


def run_task(t):
    import torch, gc
    gc.collect(); torch.cuda.empty_cache()
    st, enc, q, N, d = t
    if st == "F": run_F(enc, q, N, d)
    elif st == "P": run_P(enc, q, N, d)
    else: run_T(enc)
    gc.collect(); torch.cuda.empty_cache()


def worker():
    import torch
    free_gb = torch.cuda.mem_get_info()[0] / 1e9; t_start = time.time(); budget = float(os.environ.get("S8_BUDGET_MIN", "92")) * 60
    print(f"worker job={os.environ.get('SLURM_JOB_ID')} gpu={torch.cuda.get_device_name(0)} free_gb={free_gb:.0f} budget_min={budget/60:.0f}", flush=True)
    os.makedirs(PARTS, exist_ok=True); os.makedirs(SCORES, exist_ok=True)
    while time.time() - t_start < budget:
        did = False
        free_gb = torch.cuda.mem_get_info()[0] / 1e9                # dynamic: two worker processes may share one GPU
        for t in tasks():
            if t[2] == 16 and free_gb < 4 + t[3] * 65536 * 16 * 2.2 / 1e9:
                continue
            if claim(t):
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
        T = tasks(); print(len(T), "tasks")
    elif sys.argv[1] == "one":
        st, enc, q, N, d = sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]); os.makedirs(PARTS, exist_ok=True); os.makedirs(SCORES, exist_ok=True); run_task((st, enc, q, N, d))
    else:
        worker()
