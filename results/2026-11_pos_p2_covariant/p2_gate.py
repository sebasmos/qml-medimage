"""P2 stage 1: the pre-screening gate (RUNBOOK.md). Reads training and validation studies only; the test patients are never loaded.
Writes aggregate tables into this folder (or into PRIV/smoke with --smoke); per-row scores go to PRIV.

    /orcd/pool/005/sebasmos/envs/qml-embed/bin/python p2_gate.py [--smoke]
"""
import argparse, json, os, time, warnings
import numpy as np, pandas as pd, torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import p2_lib as L

ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); A = ap.parse_args()
OUT = os.path.join(L.PRIV, "smoke") if A.smoke else L.HERE
SC = os.path.join(L.PRIV, "smoke_scores" if A.smoke else "scores"); os.makedirs(OUT, exist_ok=True); os.makedirs(SC, exist_ok=True)
warnings.filterwarnings("ignore", category=ConvergenceWarning)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(L.SEED); T0 = time.time()
S_GRID = L.S_GRID[:2] if A.smoke else L.S_GRID; A_GRID = L.A_GRID[:1] if A.smoke else L.A_GRID
GAMMA = L.GAMMA_GRID[1:4] if A.smoke else L.GAMMA_GRID


def log(*a): print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


# ---------------------------------------------------------------- data (training and validation rows only)
co = np.load(f"{L.PRIV}/cohort.npz"); ft = np.load(f"{L.PRIV}/feats.npz")
keep = (co["split"] < 2) & co["ok"]
if A.smoke:
    r = np.random.RandomState(0); ix = np.where(keep)[0]; keep = np.zeros_like(keep); keep[r.choice(ix, 500, replace=False)] = True
split = co["split"][keep]; fold = co["fold"][keep]; subj = co["subject"][keep]
F = {k: ft[k][keep] for k in ft.files}
Y = {t: co[t][keep] for t in L.TARGETS}
N = int(keep.sum()); log("rows", N, "train", int((split == 0).sum()), "validation", int((split == 1).sum()), "device", DEV)


# ---------------------------------------------------------------- the covariant circuit (exact state vectors, 12 qubits)
def coupling_unitary(alpha):
    """exp(-i alpha H), H = sum over pairs of elements u<v and positions k of SWAP(qubit (u,k), qubit (v,k)). Commutes with every permutation of the elements."""
    D = 2 ** L.Q; idx = np.arange(D); H = np.zeros((D, D))
    for u in range(L.V):
        for v in range(u + 1, L.V):
            for k in range(L.BQ):
                a, b = L.Q - 1 - (u * L.BQ + k), L.Q - 1 - (v * L.BQ + k)
                ba, bb = (idx >> a) & 1, (idx >> b) & 1
                j = idx ^ ((ba ^ bb) << a) ^ ((ba ^ bb) << b); H[idx, j] += 1
    w, U = np.linalg.eigh(H)
    return torch.tensor((U * np.exp(-1j * alpha * w)) @ U.T, dtype=torch.complex64, device=DEV)


def fiducial(entangled):
    if not entangled:
        p = torch.zeros(2 ** L.Q, dtype=torch.complex64); p[0] = 1; return p.to(DEV)
    d = np.zeros(16)                                      # Dicke state of 4 qubits with 2 excitations, one qubit from each element
    for i in range(16):
        if bin(i).count("1") == 2: d[i] = 1 / np.sqrt(6)
    d = d.reshape(2, 2, 2, 2)
    p = np.einsum("adgj,behk,cfil->abcdefghijkl", d, d, d).reshape(-1)     # qubit (u,k) is tensor axis 3u+k
    return torch.tensor(p, dtype=torch.complex64, device=DEV)


UC = {}


def states(X, s, alpha, coupled):
    """X: (n, 4, 3) standardised inputs. Each layer: Rz(a) Ry(a) on every qubit with a = s * x (same map for every element), then the coupling."""
    n = X.shape[0]; a = torch.tensor(s * np.clip(X, -4, 4).reshape(n, L.Q), dtype=torch.float32, device=DEV)
    c, sn = torch.cos(a / 2), torch.sin(a / 2); em, ep = torch.exp(-0.5j * a), torch.exp(0.5j * a)
    G = torch.stack([torch.stack([em * c, -em * sn], -1), torch.stack([ep * sn, ep * c], -1)], -2)      # (n, 12, 2, 2)
    psi = fiducial(coupled).repeat(n, 1)
    if coupled and alpha not in UC: UC[alpha] = coupling_unitary(alpha)
    for _ in range(L.LAYERS):
        psi = psi.reshape([n] + [2] * L.Q)
        for j in range(L.Q):
            psi = torch.einsum("nab,n...b->n...a", G[:, j], psi.movedim(j + 1, -1)).movedim(-1, j + 1)
        psi = psi.reshape(n, -1)
        if coupled: psi = psi @ UC[alpha].T
    return psi


def permute_elements(psi, g):
    n = psi.shape[0]; return psi.reshape(n, 8, 8, 8, 8).permute(0, *[1 + i for i in g]).reshape(n, -1)


def twirled_gram(PA, PB):
    """K(X, X') = mean over the 24 permutations g of |<psi(X)| V(g) |psi(X')>|^2: invariant to the order of the elements of either set."""
    K = torch.zeros(PA.shape[0], PB.shape[0], dtype=torch.float64, device=DEV)
    for g in L.PERMS:
        K += (PA.conj() @ permute_elements(PB, g).T).abs().double() ** 2
    return (K / len(L.PERMS)).cpu().numpy()


def cosine_norm(K):
    d = np.sqrt(np.diag(K)); return K / d[:, None] / d[None]


def ga_rbf(X, gamma=None):
    """Classical counterpart with the same symmetry: mean over the 24 permutations of exp(-gamma |X - gX'|^2) on the same 12 inputs.
    With gamma None returns the permutation-matched squared distance, min over g."""
    n = X.shape[0]; A0 = X.reshape(n, -1).astype(np.float64); na = (A0 * A0).sum(1)
    out = np.zeros((n, n)) if gamma is not None else np.full((n, n), np.inf)
    for g in L.PERMS:
        Bg = X[:, list(g), :].reshape(n, -1).astype(np.float64); d2 = np.maximum(na[:, None] + na[None] - 2 * A0 @ Bg.T, 0)
        if gamma is None: out = np.minimum(out, d2)
        else: out += np.exp(-gamma * d2)
    return out if gamma is None else out / len(L.PERMS)


# ---------------------------------------------------------------- fitting helpers
def auc(y, s): return float(roc_auc_score(y, s))


def cv_feature_model(make, grid, X, y, m):
    """m: boolean mask of the rows of this target. Hyperparameter by the 3 pinned patient folds inside training; then one validation score."""
    tr = m & (split == 0); va = m & (split == 1); inner = []
    for g in grid:
        a = []
        for k in range(3):
            i0 = tr & (fold != k); i1 = tr & (fold == k); mdl = make(g).fit(X[i0], y[i0])
            a.append(auc(y[i1], mdl.predict_proba(X[i1])[:, 1]))
        inner.append(np.mean(a))
    b = int(np.argmax(inner)); mdl = make(grid[b]).fit(X[tr], y[tr]); sc = mdl.predict_proba(X[va])[:, 1]
    return dict(val=auc(y[va], sc), inner=float(inner[b]), config=str(grid[b]), edge=int(b in (0, len(grid) - 1)), n_grid=len(grid), scores=sc)


def logreg(C): return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=3000))


def cv_kernel(Ks, names, y, m, edge_names):
    """Ks: list of Gram matrices over all rows (cosine-normalised). Kernel parameter and C chosen jointly by the pinned inner folds."""
    tr = np.where(m & (split == 0))[0]; va = np.where(m & (split == 1))[0]; f = fold[tr]; best = None; capped = 0; nfit = 0
    for K, nm in zip(Ks, names):
        for ci, C in enumerate(L.C_SVM):
            a = []
            for k in range(3):
                i0, i1 = tr[f != k], tr[f == k]
                with warnings.catch_warnings(record=True) as wr:
                    warnings.simplefilter("always"); mdl = SVC(kernel="precomputed", C=C, class_weight="balanced", max_iter=2_000_000).fit(K[np.ix_(i0, i0)], y[i0])
                    capped += any(issubclass(x.category, ConvergenceWarning) for x in wr); nfit += 1
                a.append(auc(y[i1], mdl.decision_function(K[np.ix_(i1, i0)])))
            if best is None or np.mean(a) > best[0]: best = (float(np.mean(a)), nm, ci, K)
    inner, nm, ci, K = best
    mdl = SVC(kernel="precomputed", C=L.C_SVM[ci], class_weight="balanced", max_iter=2_000_000).fit(K[np.ix_(tr, tr)], y[tr])
    sc = mdl.decision_function(K[np.ix_(va, tr)])
    return dict(val=auc(y[va], sc), inner=inner, config=f"{nm}; C={L.C_SVM[ci]:g}", edge=int(ci in (0, len(L.C_SVM) - 1)),
                edge_kernel=int(nm in edge_names), n_grid=len(names) * len(L.C_SVM), capped_share=capped / nfit, scores=sc, kname=nm)


def boot(y, a, b, sj, n=2000):
    """patient bootstrap of AUC(a) - AUC(b) on the validation rows, 90 percent interval."""
    r = np.random.RandomState(L.SEED); u = np.unique(sj); rows = [np.where(sj == p)[0] for p in u]; out = []
    for _ in range(n):
        ix = np.concatenate([rows[i] for i in r.randint(0, len(u), len(u))])
        if len(np.unique(y[ix])) < 2: continue
        out.append(roc_auc_score(y[ix], a[ix]) - roc_auc_score(y[ix], b[ix]))
    return float(np.percentile(out, 5)), float(np.percentile(out, 95))


def sqrtm(K):
    w, U = np.linalg.eigh(K); return (U * np.sqrt(np.clip(w, 0, None))) @ U.T


def gate2(KQ, KCs, D2, y, pooledD2):
    """On up to 400 training studies. corr(-ln K_Q, permutation-matched squared distance); geometric difference g(K_C -> K_Q) with ridge 1,
    K_C the group-averaged RBF at the bandwidth that makes g smallest; kernels scaled to trace n."""
    n = len(y); iu = np.triu_indices(n, 1); lk = -np.log(np.clip(KQ[iu], 1e-12, None))
    corr = float(np.corrcoef(lk, D2[iu])[0, 1]); corr_pool = float(np.corrcoef(lk, pooledD2[iu])[0, 1])
    Kh = sqrtm(KQ); res = {}
    for lam in (1.0, 1e-3):
        gs = [float(np.sqrt(np.linalg.eigvalsh(Kh @ np.linalg.solve(KC + lam * np.eye(n), Kh)).max())) for KC in KCs]
        res[lam] = (min(gs), int(np.argmin(gs)))
    yc = 2.0 * y - 1; yc = yc - yc.mean()

    def s_align(K): return float(yc @ np.linalg.solve(K + 1.0 * np.eye(n), yc))
    def kta(K):
        Hc = np.eye(n) - 1.0 / n; Kc = Hc @ K @ Hc; return float(yc @ Kc @ yc / (np.linalg.norm(Kc) * (yc @ yc)))
    kc = KCs[res[1.0][1]]
    return dict(g2_n=n, g2_corr=corr, g2_corr_pooled_distance=corr_pool, g2_g=res[1.0][0], g2_g_gamma=GAMMA[res[1.0][1]], g2_g_ridge_1e3=res[1e-3][0],
                g2_g_reverse=float(np.sqrt(np.linalg.eigvalsh(sqrtm(kc) @ np.linalg.solve(KQ + np.eye(n), sqrtm(kc))).max())),
                g2_s_quantum=s_align(KQ), g2_s_classical=s_align(kc), g2_kta_quantum=kta(KQ), g2_kta_classical=kta(kc),
                g2_offdiag_mean_quantum=float(KQ[iu].mean()), g2_offdiag_sd_quantum=float(KQ[iu].std()))


# ---------------------------------------------------------------- check of the symmetry (random inputs, no data)
r = np.random.RandomState(1); Xa = r.normal(size=(6, L.V, L.BQ)).astype(np.float32); Xb = r.normal(size=(5, L.V, L.BQ)).astype(np.float32)
chk = []
for coupled in (True, False):
    al = A_GRID[0] if coupled else 0.0
    K0 = twirled_gram(states(Xa, 0.6, al, coupled), states(Xb, 0.6, al, coupled)); dev = 0.0; devcov = 0.0
    for g in (L.PERMS[5], L.PERMS[13], L.PERMS[23]):
        K1 = twirled_gram(states(Xa[:, list(g)], 0.6, al, coupled), states(Xb[:, list(g[::-1])], 0.6, al, coupled)); dev = max(dev, float(np.abs(K1 - K0).max()))
        pa = states(Xa, 0.6, al, coupled); pg = states(Xa[:, list(g)], 0.6, al, coupled)
        f = max((pg.conj() * permute_elements(pa, h)).sum(1).abs().min().item() for h in (g, tuple(np.argsort(g))))
        devcov = max(devcov, 1 - f)
    Kplain = (states(Xa, 0.6, al, coupled).conj() @ states(Xb[:, [1, 0, 2, 3]], 0.6, al, coupled).T).abs().double().cpu().numpy() ** 2
    Kplain0 = (states(Xa, 0.6, al, coupled).conj() @ states(Xb, 0.6, al, coupled).T).abs().double().cpu().numpy() ** 2
    chk.append(dict(circuit="with couplings" if coupled else "without couplings", max_abs_change_of_twirled_kernel_under_permutations=dev,
                    max_deviation_from_covariance=devcov, max_abs_change_of_untwirled_fidelity_under_one_swap=float(np.abs(Kplain - Kplain0).max())))
pd.DataFrame(chk).to_csv(os.path.join(OUT, "covariance_check.csv"), index=False); log("covariance check", json.dumps(chk))
assert all(c["max_abs_change_of_twirled_kernel_under_permutations"] < 1e-4 and c["max_deviation_from_covariance"] < 1e-4 for c in chk)

# ---------------------------------------------------------------- kernels per representation (labels not used)
KERN = {}; geo_rows = []
for rep in L.REPS:
    X = F[rep]; KQ = {}; KP = {}
    for s in S_GRID:
        for al in A_GRID:
            P = states(X, s, al, True); KQ[f"s={s:g}; alpha={al:g}"] = cosine_norm(twirled_gram(P, P)); del P
        P = states(X, s, 0.0, False); KP[f"s={s:g}"] = cosine_norm(twirled_gram(P, P)); del P
        log(rep, "quantum kernels at s", s)
    KC = {f"gamma={g:g}": cosine_norm(ga_rbf(X, g)) for g in GAMMA}
    KERN[rep] = dict(q=KQ, p=KP, c=KC, d2=ga_rbf(X, None)); log(rep, "classical kernels")
Pm = F["pooled3"].astype(np.float64); gp = (Pm * Pm).sum(1); POOLD2 = np.maximum(gp[:, None] + gp[None] - 2 * Pm @ Pm.T, 0)

# ---------------------------------------------------------------- models and the three checks per cell
mrows = []; srows = []
EDGE_Q = {f"s={s:g}; alpha={al:g}" for s in (S_GRID[0], S_GRID[-1]) for al in A_GRID}      # bandwidth s at either end of its grid
EDGE_P = {f"s={s:g}" for s in (S_GRID[0], S_GRID[-1])}; EDGE_C = {f"gamma={g:g}" for g in (GAMMA[0], GAMMA[-1])}
for t in L.TARGETS:
    y = Y[t]; m = y >= 0; va = m & (split == 1); yv = y[va]; sj = subj[va]; R = {}
    R["lin_pooled_1024"] = cv_feature_model(logreg, L.C_LIN, F["mean_all"], y, m)
    R["lin_pooled_3"] = cv_feature_model(logreg, L.C_LIN, F["pooled3"], y, m)
    gg = [(lr, lf) for lr in (0.03, 0.1) for lf in (7, 15)] if not A.smoke else [(0.1, 7)]
    R["gbdt_pooled_pca64"] = cv_feature_model(lambda g: HistGradientBoostingClassifier(max_iter=200, learning_rate=g[0], max_leaf_nodes=g[1], l2_regularization=1.0,
                                                                                       class_weight="balanced", random_state=0), gg, F["pca64_mean"], y, m)
    mg_ = [(hh, al) for hh in ((64,), (128, 64)) for al in (1e-3, 1e-1, 1.0)] if not A.smoke else [((64,), 1e-1)]
    R["mlp_pooled_pca64"] = cv_feature_model(lambda g: make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=g[0], alpha=g[1], max_iter=300, random_state=0)),
                                             mg_, F["pca64_mean"], y, m)
    R["set_stats_logreg"] = cv_feature_model(logreg, L.C_LIN, F["set_stats"], y, m)
    R["set_stats_gbdt"] = cv_feature_model(lambda g: HistGradientBoostingClassifier(max_iter=200, learning_rate=g[0], max_leaf_nodes=g[1], l2_regularization=1.0,
                                                                                    class_weight="balanced", random_state=0), gg, F["set_stats"], y, m)
    R["set_mean_embedding_rff"] = cv_feature_model(logreg, L.C_LIN, F["rff_mean"], y, m)
    R["pseudo_view_concat_logreg"] = cv_feature_model(logreg, L.C_LIN, F["pv_concat"], y, m)
    R["pseudo_view_concat_gbdt"] = cv_feature_model(lambda g: HistGradientBoostingClassifier(max_iter=200, learning_rate=g[0], max_leaf_nodes=g[1], l2_regularization=1.0,
                                                                                           class_weight="balanced", random_state=0), gg, F["pv_concat"], y, m)
    log(t, "feature models done")
    for rep in L.REPS:
        Kd = KERN[rep]; RR = dict(R)
        RR["quantum_covariant"] = cv_kernel(list(Kd["q"].values()), list(Kd["q"].keys()), y, m, EDGE_Q)
        RR["quantum_no_coupling"] = cv_kernel(list(Kd["p"].values()), list(Kd["p"].keys()), y, m, EDGE_P)
        RR["classical_group_averaged_rbf"] = cv_kernel(list(Kd["c"].values()), list(Kd["c"].keys()), y, m, EDGE_C)
        oracles = ["gbdt_pooled_pca64", "mlp_pooled_pca64", "set_stats_logreg", "set_stats_gbdt", "set_mean_embedding_rff", "pseudo_view_concat_logreg",
                   "pseudo_view_concat_gbdt", "classical_group_averaged_rbf"]
        orc = max(oracles, key=lambda k: RR[k]["val"]); lin = "lin_pooled_1024"
        # check 2 on up to 400 training studies of this target, at the kernel chosen by the inner folds
        tr = np.where(m & (split == 0))[0]; ix = np.sort(np.random.RandomState(L.SEED).choice(tr, min(400, len(tr)), replace=False)); sub = np.ix_(ix, ix)
        sc = len(ix) / np.trace(Kd["q"][RR["quantum_covariant"]["kname"]][sub])
        g2 = gate2(Kd["q"][RR["quantum_covariant"]["kname"]][sub] * sc, [Kd["c"][k][sub] for k in Kd["c"]], Kd["d2"][sub], y[ix], POOLD2[sub])
        for kn, K in Kd["q"].items():
            x = gate2(K[sub], [Kd["c"][k][sub] for k in Kd["c"]], Kd["d2"][sub], y[ix], POOLD2[sub]); geo_rows.append(dict(representation=rep, target=t, quantum_config=kn,
                      chosen=int(kn == RR["quantum_covariant"]["kname"]), **x))
        q, p, c = RR["quantum_covariant"], RR["quantum_no_coupling"], RR["classical_group_averaged_rbf"]
        gap = RR[orc]["val"] - RR[lin]["val"]; drop = q["val"] - p["val"]
        ci1 = boot(yv, RR[orc]["scores"], RR[lin]["scores"], sj); ci3 = boot(yv, q["scores"], p["scores"], sj)
        ciqc = boot(yv, q["scores"], c["scores"], sj); ciql = boot(yv, q["scores"], RR[lin]["scores"], sj); ciqo = boot(yv, q["scores"], RR[orc]["scores"], sj)
        p1 = gap >= L.G1_MIN_GAP; p2 = (g2["g2_corr"] < L.G2_MAX_CORR) and (g2["g2_g"] >= L.G2_MIN_G); p3 = drop >= L.G3_MIN_DROP
        srows.append(dict(representation=rep, target=t, n_train=int((m & (split == 0)).sum()), n_validation=int(va.sum()), positives_validation=int(yv.sum()),
                          linear_model=lin, auc_linear=RR[lin]["val"], best_classical_nonlinear_or_set=orc, auc_best_classical=RR[orc]["val"],
                          g1_gap=gap, g1_lo=ci1[0], g1_hi=ci1[1], g1_pass=int(p1),
                          **g2, g2_pass=int(p2),
                          auc_quantum_covariant=q["val"], auc_quantum_no_coupling=p["val"], g3_drop=drop, g3_lo=ci3[0], g3_hi=ci3[1], g3_pass=int(p3),
                          cell_pass=int(p1 and p2 and p3),
                          auc_classical_group_averaged_rbf=c["val"], quantum_minus_group_averaged_rbf=q["val"] - c["val"], qc_lo=ciqc[0], qc_hi=ciqc[1],
                          quantum_minus_linear=q["val"] - RR[lin]["val"], ql_lo=ciql[0], ql_hi=ciql[1],
                          quantum_minus_best_classical=q["val"] - RR[orc]["val"], qo_lo=ciqo[0], qo_hi=ciqo[1]))
        for k, v in RR.items():
            if k in R and rep != L.REPS[0]: continue
            mrows.append(dict(representation=rep if k not in R else "all", target=t, model=k, auc_inner_folds=v["inner"], auc_validation=v["val"], config=v["config"],
                              n_grid=v["n_grid"], C_on_grid_edge=v["edge"], kernel_parameter_on_grid_edge=v.get("edge_kernel", ""), share_of_fits_at_iteration_cap=v.get("capped_share", "")))
            np.save(os.path.join(SC, f"{rep if k not in R else 'all'}_{t}_{k}.npy"), v["scores"])
        log(rep, t, f"gap {gap:+.4f} corr {g2['g2_corr']:.3f} g {g2['g2_g']:.2f} drop {drop:+.4f} pass {int(p1 and p2 and p3)}")
        pd.DataFrame(srows).to_csv(os.path.join(OUT, "gate_summary.csv"), index=False, float_format="%.6g")
        pd.DataFrame(mrows).to_csv(os.path.join(OUT, "gate_models.csv"), index=False, float_format="%.6g")
        pd.DataFrame(geo_rows).to_csv(os.path.join(OUT, "gate_geometry_all_configs.csv"), index=False, float_format="%.6g")
S = pd.DataFrame(srows)
json.dump(dict(cells=len(S), cells_passing=int(S.cell_pass.sum()), g1_pass=int(S.g1_pass.sum()), g2_pass=int(S.g2_pass.sum()), g3_pass=int(S.g3_pass.sum()),
               status="GATE PASSED in at least one cell" if S.cell_pass.sum() else "SCREENED OUT", smoke=bool(A.smoke), rows=N, device=DEV,
               seconds=round(time.time() - T0)), open(os.path.join(OUT, "gate_status.json"), "w"), indent=1)
log("done", open(os.path.join(OUT, "gate_status.json")).read())
