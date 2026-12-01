"""P1 pre-screening gate (RUNBOOK.md): three checks on ONE training fold (train patients -> validation patients); the test patients are never read.

    python p1_gate.py [--smoke] [--reps r2,r1]

Writes aggregates into this folder (gate_models.csv, gate.csv, gate_summary.json); per-row scores and cached features stay under PRIV.
With --smoke: small grids, whatever part of the extraction exists, outputs under PRIV/smoke only (not a result)."""
import itertools, json, os, sys, time
import numpy as np, pandas as pd, torch
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
import p1_lib as L

SMOKE = "--smoke" in sys.argv
REPS = (sys.argv[sys.argv.index("--reps") + 1].split(",") if "--reps" in sys.argv else ["r2", "r1"])
OUTD = os.path.join(L.PRIV, "smoke") if SMOKE else L.HERE
SCO = os.path.join(L.PRIV, "smoke_scores" if SMOKE else "gate_scores"); os.makedirs(OUTD, exist_ok=True); os.makedirs(SCO, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
NJ = int(os.environ.get("SLURM_CPUS_PER_TASK", 8))
CO = np.load(f"{L.PRIV}/cohort.npz")
q = L.Q


# ----------------------------------------------------------------------------------------------------------------- data
def load(rep):
    """Sequences [n, T, 1024] and the cohort row of the study each sequence belongs to."""
    if rep == "r1":
        ok = CO["ok_r1"]; return np.load(f"{L.PRIV}/seq_r1.npy")[ok].astype(np.float32), np.where(ok)[0]
    C = pd.read_parquet(f"{L.PRIV}/clips_r2.parquet"); pos = {s: i for i, s in enumerate(CO["study"])}
    X, own = [], []
    for p in range((len(C) + 511) // 512):
        fn = f"{L.PRIV}/r2/part_{p:04d}.npz"
        if not os.path.exists(fn):
            assert SMOKE, f"extraction incomplete: {fn}"; continue
        z = np.load(fn); m = z["nfr"] >= L.N_FRAMES
        X.append(z["X"][m].astype(np.float32)); own.append(np.array([pos[s] for s in C.study_id.values[p * 512:(p + 1) * 512]])[m])
    return np.concatenate(X), np.concatenate(own)


def inner_folds(subj):
    """Pinned 3 patient folds of the training patients (integer arithmetic only, so the same on every CPU type)."""
    u = np.unique(subj); perm = np.random.RandomState(L.SEED + 1).permutation(len(u)); f = dict(zip(u[perm], np.arange(len(u)) % 3))
    return np.array([f[s] for s in subj])


def study_mean(F, own, studies):
    idx = np.searchsorted(studies, own); out = np.zeros((len(studies), F.shape[1]), np.float64); np.add.at(out, idx, F)
    return (out / np.bincount(idx, minlength=len(studies))[:, None]).astype(np.float32)


# ------------------------------------------------------------------------------------------------------------- readouts
def logreg(C):
    return LogisticRegression(C=C, max_iter=3000, class_weight="balanced")


def cv_readout(F, y, fold, tr, va, grid=L.C_GRID):
    """Linear readout: C by the pinned inner folds of the training studies, refit on train, score validation."""
    sc = StandardScaler().fit(F[tr]); A = sc.transform(F); itr = np.where(tr)[0]; best = (-1, None)
    for C in grid:
        a = []
        for k in range(3):
            i1 = itr[fold[itr] != k]; i2 = itr[fold[itr] == k]
            a.append(roc_auc_score(y[i2], logreg(C).fit(A[i1], y[i1]).decision_function(A[i2])))
        if np.mean(a) > best[0]: best = (float(np.mean(a)), C)
    s = logreg(best[1]).fit(A[tr], y[tr]).decision_function(A[va])
    return dict(inner=best[0], C=best[1], edge=best[1] in (grid[0], grid[-1]), val=float(roc_auc_score(y[va], s)), score=s)


def cv_model(make, grid, F, y, fold, tr, va):
    sc = StandardScaler().fit(F[tr]); A = sc.transform(F); itr = np.where(tr)[0]; best = (-1, None)
    for g in grid:
        a = []
        for k in range(3):
            i1 = itr[fold[itr] != k]; i2 = itr[fold[itr] == k]
            a.append(roc_auc_score(y[i2], make(g).fit(A[i1], y[i1]).predict_proba(A[i2])[:, 1]))
        if np.mean(a) > best[0]: best = (float(np.mean(a)), g)
    s = make(best[1]).fit(A[tr], y[tr]).predict_proba(A[va])[:, 1]
    return dict(inner=best[0], C=str(best[1]), edge=False, val=float(roc_auc_score(y[va], s)), score=s)


# ----------------------------------------------------------------------------------------------------------- reservoirs
def esn_features(U, h, rho, leak, s, seed=L.SEED):
    rs = np.random.RandomState(seed + h); W = rs.randn(h, h) / np.sqrt(h); W *= rho / np.abs(np.linalg.eigvals(W)).max()
    Win = rs.uniform(-1, 1, (h, U.shape[2])); b = rs.uniform(-0.2, 0.2, h)
    x = np.zeros((U.shape[0], h), np.float32); acc = np.zeros_like(x)
    for t in range(U.shape[1]):
        x = (1 - leak) * x + leak * np.tanh(x @ W.T.astype(np.float32) + s * (U[:, t] @ Win.T.astype(np.float32)) + b.astype(np.float32)); acc += x
    return np.concatenate([acc / U.shape[1], x], 1)


def _ops(q):
    I = np.eye(2, dtype=complex); X = np.array([[0, 1], [1, 0]], complex); Y = np.array([[0, -1j], [1j, 0]]); Z = np.diag([1.0 + 0j, -1.0])
    def op(d):
        M = np.array([[1.0 + 0j]])
        for i in range(q): M = np.kron(M, d.get(i, I))
        return M
    return X, Y, Z, op


def qrc_setup(q, dt, coupled, seed=L.SEED):
    """H = sum_{i<j} J_ij (X_i X_j + Y_i Y_j + Z_i Z_j) + sum_i h_i Z_i, J_ij and h_i uniform on [-1, 1]; coupled=False sets every J_ij to 0."""
    X, Y, Z, op = _ops(q); rs = np.random.RandomState(seed); J = rs.uniform(-1, 1, (q, q)); h = rs.uniform(-1, 1, q)
    H = sum(h[i] * op({i: Z}) for i in range(q))
    if coupled:
        for i, j in itertools.combinations(range(q), 2):
            H = H + J[i, j] * (op({i: X, j: X}) + op({i: Y, j: Y}) + op({i: Z, j: Z}))
    w, v = np.linalg.eigh(H); Ur = (v * np.exp(-1j * w * dt)) @ v.conj().T
    P = [op({i: A}) for A in (X, Y, Z) for i in range(q)] + [op({i: Z, j: Z}) for i, j in itertools.combinations(range(q), 2)] \
        + [op({i: X, j: X}) for i, j in itertools.combinations(range(q), 2)]
    P = np.stack(P)
    return torch.tensor(Ur, dtype=torch.complex64, device=DEV), torch.tensor(P.transpose(0, 2, 1).reshape(len(P), -1).T.copy(), dtype=torch.complex64, device=DEV)


def qrc_features(U, dt, gamma, coupled, batch=512):
    """Density-matrix simulation of the driven reservoir. Each step: partial reset of every qubit to |0> with rate gamma, input rotations
    Rz(a_i) Ry(a_i) with a_i = (pi / 2) tanh(u_i), reservoir evolution exp(-i H dt), then the 1- and 2-body Pauli expectations.
    Readout features: mean over the steps and the last step."""
    Ur, PT = qrc_setup(q, dt, coupled); n, T, _ = U.shape; d = 2 ** q; out = []
    for b0 in range(0, n, batch):
        a = torch.tensor(np.pi / 2 * np.tanh(U[b0:b0 + batch]), dtype=torch.float32, device=DEV); Bn = a.shape[0]
        rho = torch.zeros(Bn, d, d, dtype=torch.complex64, device=DEV); rho[:, 0, 0] = 1; acc = torch.zeros(Bn, PT.shape[1], device=DEV)
        for t in range(T):
            for i in range(q):
                sh = (Bn, 2 ** i, 2, 2 ** (q - i - 1), 2 ** i, 2, 2 ** (q - i - 1)); R = rho.view(sh)
                tr = R[:, :, 0, :, :, 0, :] + R[:, :, 1, :, :, 1, :]
                rho = (rho * (1 - gamma)).contiguous(); R = rho.view(sh); R[:, :, 0, :, :, 0, :] += gamma * tr
            V = torch.ones(Bn, 1, 1, dtype=torch.complex64, device=DEV)
            for i in range(q):
                c, s = torch.cos(a[:, t, i] / 2), torch.sin(a[:, t, i] / 2); e = torch.exp(-0.5j * a[:, t, i].to(torch.complex64))
                g = torch.stack([torch.stack([e * c, -e * s], 1), torch.stack([e.conj() * s, e.conj() * c], 1)], 1)      # Rz(a) Ry(a)
                k = V.shape[1]; V = (V[:, :, None, :, None] * g[:, None, :, None, :]).reshape(Bn, 2 * k, 2 * k)
            V = Ur[None] @ V; rho = V @ rho @ V.conj().transpose(1, 2)
            ex = (rho.reshape(Bn, -1) @ PT).real; acc += ex
        out.append(torch.cat([acc / T, ex], 1).cpu().numpy())
    return np.concatenate(out)


def gru_scores(Zs, own, studies, y, fold, tr, va):
    """Small GRU on the sequences (label of the study); width, weight decay and epochs by the pinned inner fold 0; study score = mean clip logit."""
    torch.manual_seed(L.SEED); idx = np.searchsorted(studies, own); X = torch.tensor(Zs, dtype=torch.float32, device=DEV); Y = torch.tensor(y[idx], dtype=torch.float32, device=DEV)
    def fit(mask, h, wd, epochs, evalmask=None):
        torch.manual_seed(L.SEED); g = torch.nn.GRU(X.shape[2], h, batch_first=True).to(DEV); lin = torch.nn.Linear(2 * h, 1).to(DEV)
        opt = torch.optim.AdamW(list(g.parameters()) + list(lin.parameters()), lr=2e-3, weight_decay=wd); ii = np.where(mask)[0]; hist = []
        pw = torch.tensor(float((1 - y[idx][mask].mean()) / max(y[idx][mask].mean(), 1e-6)), device=DEV)
        def fwd(x, train):
            if train: x = torch.nn.functional.dropout(x, 0.3)
            o, hn = g(x); return lin(torch.cat([o.mean(1), hn[-1]], 1)).squeeze(1)
        rs = np.random.RandomState(L.SEED)
        for ep in range(epochs):
            g.train(); p = rs.permutation(ii)
            for b in range(0, len(p), 256):
                j = torch.tensor(p[b:b + 256], device=DEV); opt.zero_grad()
                torch.nn.functional.binary_cross_entropy_with_logits(fwd(X[j], True), Y[j], pos_weight=pw).backward(); opt.step()
            if evalmask is not None:
                g.eval()
                with torch.no_grad(): s = fwd(X, False).cpu().numpy()
                S = study_mean(s[:, None], own, studies)[:, 0]; hist.append(roc_auc_score(y[evalmask], S[evalmask]))
        g.eval()
        with torch.no_grad(): s = fwd(X, False).cpu().numpy()
        return study_mean(s[:, None], own, studies)[:, 0], hist
    i1 = tr & (fold != 0); i2 = tr & (fold == 0); best = (-1, None)
    for h in ([32] if SMOKE else [32, 64]):
        for wd in ([1e-2] if SMOKE else [1e-3, 1e-1]):
            _, hist = fit(i1[idx], h, wd, 8 if SMOKE else 40, i2)
            if max(hist) > best[0]: best = (float(max(hist)), (h, wd, int(np.argmax(hist)) + 1))
    S, _ = fit(tr[idx], *best[1])
    return dict(inner=best[0], C=str(best[1]), edge=False, val=float(roc_auc_score(y[va], S[va])), score=S[va])


# ------------------------------------------------------------------------------------------------------------- gate 2
def gate2(Fq, Xp, y, seed=L.SEED):
    """Reservoir-feature geometry against pooled-input geometry on up to 400 training studies."""
    rs = np.random.RandomState(seed); ix = rs.permutation(len(y))[:400]; A = Fq[ix].astype(np.float64); Bx = Xp[ix].astype(np.float64); yy = 2.0 * y[ix] - 1
    def d2(M): g = (M * M).sum(1); return np.maximum(g[:, None] + g[None] - 2 * M @ M.T, 0)
    DQ, DX = d2(A), d2(Bx); iu = np.triu_indices(len(ix), 1); corr = float(np.corrcoef(DQ[iu], DX[iu])[0, 1])
    KQ = np.exp(-DQ / np.median(DQ[iu])); w, v = np.linalg.eigh(KQ); Kh = (v * np.sqrt(np.maximum(w, 0))) @ v.T; res = {}
    for lam in (1.0, 1e-3):
        gs = []
        for gam in (0.1, 0.3, 1.0, 3.0, 10.0):
            KR = np.exp(-gam * DX / np.median(DX[iu])); M = Kh @ np.linalg.solve(KR + lam * np.eye(len(ix)), Kh)
            gs.append(float(np.sqrt(np.linalg.eigvalsh((M + M.T) / 2).max())))
        res[lam] = (min(gs), (0.1, 0.3, 1.0, 3.0, 10.0)[int(np.argmin(gs))])
    KR = np.exp(-res[1.0][1] * DX / np.median(DX[iu]))
    sQ = float(yy @ np.linalg.solve(KQ + np.eye(len(ix)), yy)); sR = float(yy @ np.linalg.solve(KR + np.eye(len(ix)), yy))
    return dict(g2_n=len(ix), g2_corr=corr, g2_g=res[1.0][0], g2_g_gamma=res[1.0][1], g2_g_lambda_1e3=res[1e-3][0], g2_s_reservoir=sQ, g2_s_rbf=sR)


def boot(y, a, b, subj, n=2000):
    """Patient bootstrap of AUC(a) - AUC(b) on the validation studies: 90 percent interval."""
    rs = np.random.RandomState(L.SEED); u = np.unique(subj); by = {s: np.where(subj == s)[0] for s in u}; d = []
    for _ in range(n):
        ix = np.concatenate([by[s] for s in rs.choice(u, len(u))])
        if y[ix].min() == y[ix].max(): continue
        d.append(roc_auc_score(y[ix], a[ix]) - roc_auc_score(y[ix], b[ix]))
    return float(np.quantile(d, 0.05)), float(np.quantile(d, 0.95))


# ---------------------------------------------------------------------------------------------------------------- main
def run_rep(rep):
    t0 = time.time(); S, own = load(rep); studies = np.unique(own); split = CO["split"][studies]; subj = CO["subject"][studies]
    assert (split[np.searchsorted(studies, own)] <= 2).all()
    trs = CO["split"][own] == 0; n, T, D = S.shape; rs = np.random.RandomState(L.SEED)
    print(rep, "sequences", n, "steps", T, "studies", len(studies), "train/val/test studies", [(split == k).sum() for k in (0, 1, 2)], flush=True)
    # label-free preprocessing, fitted on the training sequences only
    ftr = S[trs].reshape(-1, D); mu, sd = ftr.mean(0), ftr.std(0) + 1e-6; S = (S - mu) / sd
    sub = rs.permutation(int(trs.sum()) * T)[:80000]; pca = PCA(64, svd_solver="full").fit(S[trs].reshape(-1, D)[sub])
    Z = pca.transform(S.reshape(-1, D)).reshape(n, T, 64); Z /= Z[trs].reshape(-1, 64).std(0)
    lev = S.mean(1); dyn = S - lev[:, None]
    pl = PCA(16, svd_solver="full").fit(lev[trs]); pd_ = PCA(16, svd_solver="full").fit(dyn[trs].reshape(-1, D)[sub])
    A = pl.transform(S.reshape(-1, D)).reshape(n, T, 16); A /= A[trs].reshape(-1, 16).std(0)
    Bd = pd_.transform(dyn.reshape(-1, D)).reshape(n, T, 16); Bd /= Bd[trs].reshape(-1, 16).std(0)
    Uq = np.concatenate([A[:, :, :q // 2], Bd[:, :, :q // 2]], 2).astype(np.float32); U32 = np.concatenate([A, Bd], 2).astype(np.float32)
    share_dyn = float(dyn[trs].var() / S[trs].var())
    # study-level feature sets (label free)
    F = {}
    F["lin_frames_mean"] = study_mean(S.mean(1), own, studies)
    F["lin_stored_all_clips"] = CO["mean_all"][studies]
    F["lin_input_q"] = study_mean(Uq.mean(1), own, studies)
    F["pca64_mean"] = study_mean(Z.mean(1), own, studies)
    F["temporal_descriptors"] = study_mean(np.concatenate([Z.mean(1), Z.std(1), np.abs(np.diff(Z, axis=1)).mean(1), Z[:, -1] - Z[:, 0]], 1), own, studies)
    eg = [(h, r, a, s) for h in (80, 256) for r in (0.5, 0.9, 1.2) for a in (0.3, 1.0) for s in (0.3, 1.0)]
    eg32 = [(256, r, a, s) for r in (0.5, 0.9, 1.2) for a in (0.3, 1.0) for s in (0.3, 1.0)]
    qg = [(dt, g) for dt in (0.5, 1.0, 2.0) for g in (0.2, 0.4)]
    if SMOKE: eg, eg32, qg = [eg[0], eg[12]], eg32[:1], qg[:2]
    for c in eg: F[("esn_q",) + c] = study_mean(esn_features(Uq, *c), own, studies)
    for c in eg32: F[("esn_32",) + c] = study_mean(esn_features(U32, *c), own, studies)
    for c in qg:
        for cp in (True, False):
            F[("qrc" if cp else "qrc_uncoupled",) + c] = study_mean(qrc_features(Uq, c[0], c[1], cp), own, studies)
        print(rep, "reservoir", c, f"{time.time() - t0:.0f}s", flush=True)
    rows, gates = [], []
    for tgt in L.TARGETS:
        y_all = CO[tgt][studies]; use = y_all >= 0; y = np.where(use, y_all, 0); tr = use & (split == 0); va = use & (split == 1); fold = np.full(len(studies), -1); fold[tr] = inner_folds(subj[tr])
        R = {}
        for m in ("lin_frames_mean", "lin_stored_all_clips", "lin_input_q", "temporal_descriptors"): R[m] = cv_readout(F[m], y, fold, tr, va)
        gb = [(lr, ml) for lr in (0.03, 0.1) for ml in (4, 8, 16)]; mg = [(hd, al) for hd in ((64,), (128, 64)) for al in (1e-2, 1.0, 10.0)]
        if SMOKE: gb, mg = gb[:1], mg[:1]
        R["gbdt_pca64"] = cv_model(lambda g: HistGradientBoostingClassifier(max_iter=200, learning_rate=g[0], max_leaf_nodes=g[1], l2_regularization=1.0, class_weight="balanced", random_state=0),
                                   gb, F["pca64_mean"], y, fold, tr, va)
        R["mlp_pca64"] = cv_model(lambda g: MLPClassifier(hidden_layer_sizes=g[0], alpha=g[1], max_iter=300, random_state=0), mg, F["pca64_mean"], y, fold, tr, va)
        R["gru_pca64"] = gru_scores(Z.astype(np.float32), own, studies, y, fold, tr, va)
        for fam, grid in (("esn_q", eg), ("esn_32", eg32), ("qrc", qg), ("qrc_uncoupled", qg)):
            res = Parallel(n_jobs=min(NJ, len(grid)))(delayed(cv_readout)(F[(fam,) + c], y, fold, tr, va) for c in grid)
            if fam == "esn_q":                                   # two capacities reported separately: 80 nodes (the reservoir's observable count) and 256 (2^q)
                for hh in (80, 256):
                    k = max((i for i, c in enumerate(grid) if c[0] == hh), key=lambda i: res[i]["inner"]); R[f"esn_q_h{hh}"] = dict(res[k], config=str(grid[k]))
            else:
                k = int(np.argmax([r["inner"] for r in res])); R[fam] = dict(res[k], config=str(grid[k]))
            if fam == "qrc": kq = grid[k]
        yv = y[va]; sv = subj[va]
        for m, r in R.items():
            rows.append(dict(rep=rep, target=tgt, model=m, config=r.get("config", ""), C=r["C"], C_on_grid_edge=bool(r["edge"]), inner_cv_auc=round(r["inner"], 4), val_auc=round(r["val"], 4),
                             n_train=int(tr.sum()), n_val=int(va.sum()), pos_share_train=round(float(y[tr].mean()), 4)))
            np.save(f"{SCO}/{rep}_{tgt}_{m}.npy", r["score"])
        lin = max(("lin_frames_mean", "lin_stored_all_clips"), key=lambda m: R[m]["val"])
        orc = max(("gbdt_pca64", "mlp_pca64", "gru_pca64", "temporal_descriptors", "esn_q_h80", "esn_q_h256", "esn_32"), key=lambda m: R[m]["val"])
        esn = max(("esn_q_h80", "esn_q_h256", "esn_32"), key=lambda m: R[m]["val"])
        g1 = R[orc]["val"] - R[lin]["val"]; g3 = R["qrc"]["val"] - R["qrc_uncoupled"]["val"]
        sc = StandardScaler().fit(F[("qrc",) + kq][tr]); G2 = gate2(sc.transform(F[("qrc",) + kq][tr]), F["lin_input_q"][tr], y[tr])
        p1, p2, p3 = g1 >= L.G1_MIN_GAP, (G2["g2_corr"] < L.G2_MAX_CORR) and (G2["g2_g"] >= L.G2_MIN_G), g3 >= L.G3_MIN_DROP
        lo1, hi1 = boot(yv, R[orc]["score"], R[lin]["score"], sv); lo3, hi3 = boot(yv, R["qrc"]["score"], R["qrc_uncoupled"]["score"], sv)
        loe, hie = boot(yv, R["qrc"]["score"], R[esn]["score"], sv); lol, hil = boot(yv, R["qrc"]["score"], R[lin]["score"], sv)
        gates.append(dict(rep=rep, target=tgt, n_train=int(tr.sum()), n_val=int(va.sum()), within_sequence_variance_share=round(share_dyn, 4),
                          best_linear=lin, best_linear_auc=round(R[lin]["val"], 4), best_oracle=orc, best_oracle_auc=round(R[orc]["val"], 4),
                          g1_gap=round(g1, 4), g1_lo90=round(lo1, 4), g1_hi90=round(hi1, 4), g1_pass=bool(p1),
                          **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in G2.items()}, g2_pass=bool(p2),
                          qrc_auc=round(R["qrc"]["val"], 4), qrc_uncoupled_auc=round(R["qrc_uncoupled"]["val"], 4), g3_drop=round(g3, 4), g3_lo90=round(lo3, 4), g3_hi90=round(hi3, 4), g3_pass=bool(p3),
                          best_esn=esn, best_esn_auc=round(R[esn]["val"], 4), qrc_minus_best_esn=round(R["qrc"]["val"] - R[esn]["val"], 4), qrc_minus_esn_lo90=round(loe, 4), qrc_minus_esn_hi90=round(hie, 4),
                          qrc_minus_best_linear=round(R["qrc"]["val"] - R[lin]["val"], 4), qrc_minus_linear_lo90=round(lol, 4), qrc_minus_linear_hi90=round(hil, 4),
                          gate_pass=bool(p1 and p2 and p3)))
        print(pd.DataFrame(gates[-1:]).T.to_string(), flush=True)
    return rows, gates


if __name__ == "__main__":
    rows, gates = [], []
    for rep in REPS:
        a, b = run_rep(rep); rows += a; gates += b
    M = pd.DataFrame(rows); G = pd.DataFrame(gates)
    M.to_csv(os.path.join(OUTD, "gate_models.csv"), index=False); G.to_csv(os.path.join(OUTD, "gate.csv"), index=False)
    summ = dict(smoke=SMOKE, reps=REPS, thresholds=dict(g1_min_gap=L.G1_MIN_GAP, g2_max_corr=L.G2_MAX_CORR, g2_min_g=L.G2_MIN_G, g3_min_drop=L.G3_MIN_DROP),
                cells=len(G), cells_pass_g1=int(G.g1_pass.sum()), cells_pass_g2=int(G.g2_pass.sum()), cells_pass_g3=int(G.g3_pass.sum()), cells_pass_all=int(G.gate_pass.sum()),
                passing_cells=[f"{r.rep}/{r.target}" for r in G.itertuples() if r.gate_pass],
                decision=("GATE PASSED for at least one cell: stage 2 may be written" if G.gate_pass.any() else "SCREENED OUT: no cell passes all three checks; stage 2 is not run"),
                linear_C_edge_share=float(M[M.model.str.startswith("lin")].C_on_grid_edge.mean()), reservoir_C_edge_share=float(M[M.model.str.startswith(("qrc", "esn"))].C_on_grid_edge.mean()),
                device=DEV, host=os.uname().nodename)
    json.dump(summ, open(os.path.join(OUTD, "gate_summary.json"), "w"), indent=1); print(json.dumps(summ, indent=1))
