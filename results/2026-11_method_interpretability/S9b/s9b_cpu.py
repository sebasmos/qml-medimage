#!/usr/bin/env python
"""S9b CPU stages (see RUNBOOK_S9b.md): partial correlations and regression (b), age-only against full-embedding references (c), stricter disagreement test (d).
  python s9b_cpu.py partial | disagree | ref   [--boot 1000]
Reads per-row S8 and S7 scores from the cluster (never copied); writes aggregate CSVs next to this file."""
import json, os, sys, warnings
_REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."] * 3))  # repo root
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); PAR = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, PAR); sys.path.insert(0, os.path.abspath(os.path.join(PAR, "..", "..")))
import s5_lib as L5
import s8_lib as L
warnings.filterwarnings("ignore")
ENCS = ["rad-dino", "medsiglip"]; QS = [8, 12, 16]; NS = [2000, 8000]; DRAWS = 5; NTEST = 6000
S7 = os.path.join(_REPO, "results/2026-11_method_larger_n/S7")
S7SC = os.path.expanduser("~/orcd/pool/s7_scale/scores")


# ------------------------------------------------------------------ moment-matrix machinery: resampling rows with replacement = integer weights
def weights(B, n, seed=0):
    rs = np.random.RandomState(seed); W = np.empty((B + 1, n))
    W[0] = 1.0
    for b in range(1, B + 1):
        W[b] = np.bincount(rs.randint(0, n, n), minlength=n)
    return W


def cov_batch(W, V):
    """(B+1, k, k) weighted covariance matrices of the columns of V under each weight row (row 0 = observed)."""
    n, k = V.shape
    s = W.sum(1)
    m = (W @ V) / s[:, None]
    E = (W @ (V[:, :, None] * V[:, None, :]).reshape(n, k * k)) / s[:, None]
    return E.reshape(-1, k, k) - m[:, :, None] * m[:, None, :]


def pcor(C, i, j, ctrl):
    idx = [i, j] + list(ctrl)
    P = np.linalg.inv(C[:, idx][:, :, idx])
    return -P[:, 0, 1] / np.sqrt(P[:, 0, 0] * P[:, 1, 1])


def corr(C, i, j):
    return C[:, i, j] / np.sqrt(C[:, i, i] * C[:, j, j])


def rss(C, y, preds):
    """Residual sum of squares / n of the OLS of column y on the columns preds (with intercept): Syy - s_yP S_PP^-1 s_Py."""
    if not preds:
        return C[:, y, y]
    Spp = C[:, preds][:, :, preds]; spy = C[:, preds, y]
    sol = np.linalg.solve(Spp, spy[:, :, None])[:, :, 0]
    return C[:, y, y] - (spy * sol).sum(1)


def ci(M):
    """M (B+1, ...) with row 0 observed: returns point, 5th, 95th percentile over rows 1.."""
    return M[0], np.nanpercentile(M[1:], 5, axis=0), np.nanpercentile(M[1:], 95, axis=0)


def rank(a):
    from scipy.stats import rankdata
    return rankdata(a)


# ------------------------------------------------------------------ (b) partial correlations and regression
def part_arrays(enc, q, N, d):
    import s8_run as R8
    part = json.load(open(f"{PAR}/parts/F_{enc}_{q}_{N}_{d}.json")); top = int(np.argmax(part["imp"]["quantum"]["shap"]))
    S = R8.setup(enc, q, N, d); M = L.meta_matrix(L.load_meta(), S["te"]); sc = np.load(f"{L.W8}/scores/F_{enc}_{q}_{N}_{d}.npz")
    return dict(dq=sc["dq"], dr=sc["dr"], top=S["Fte"][:, top], top_idx=top, **M)


def run_partial(B):
    W = weights(B, NTEST); rows_p, rows_r = [], []
    CORR = ["zero_age", "zero_ap", "zero_portable", "p_age_ctrl_ap_portable", "p_ap_ctrl_age", "p_ap_ctrl_age_portable", "p_portable_ctrl_age_ap"]
    GROUPS = {"age": 0, "sex": 1, "race": 2, "view": 3, "portable": 4}
    for enc in ENCS:
        for q in QS:
            for N in NS:
                accP = {(x, s): [] for x in ("decision_quantum", "top_component") for s in CORR}
                accR = {}
                for d in range(DRAWS):
                    A = part_arrays(enc, q, N, d)
                    for xname, x, sgn in (("decision_quantum", A["dq"], False), ("top_component", A["top"], True)):
                        V = np.column_stack([rank(x), rank(A["age"]), rank(A["ap"]), rank(A["portable"])]).astype(float)
                        C = cov_batch(W, V)
                        st = dict(zero_age=corr(C, 0, 1), zero_ap=corr(C, 0, 2), zero_portable=corr(C, 0, 3), p_age_ctrl_ap_portable=pcor(C, 0, 1, [2, 3]),
                                  p_ap_ctrl_age=pcor(C, 0, 2, [1]), p_ap_ctrl_age_portable=pcor(C, 0, 2, [1, 3]), p_portable_ctrl_age_ap=pcor(C, 0, 3, [1, 2]))
                        for s in CORR:
                            accP[(xname, s)].append(np.abs(st[s]) if sgn else st[s])
                    ag = (A["age"] - A["age"].mean()) / A["age"].std()
                    for rname, y in (("quantum", A["dq"]), ("rbf", A["dr"])):
                        for variant in ("linear", "poly"):
                            cols = [ag] if variant == "linear" else [ag, ag ** 2]
                            na = len(cols)
                            V = np.column_stack([(y - y.mean()) / y.std()] + cols + [A["sex_f"], A["black"], A["hispanic"], A["asian"], A["other"], A["ap"], A["portable"]]).astype(float)
                            C = cov_batch(W, V)
                            g = dict(age=list(range(1, 1 + na)), sex=[1 + na], race=list(range(2 + na, 6 + na)), view=[6 + na], portable=[7 + na])
                            full = [c for v in g.values() for c in v]
                            r_full = rss(C, 0, full); r2 = 1 - r_full / C[:, 0, 0]
                            res = {"r2_full": r2}
                            for gn, cs in g.items():
                                r_wo = rss(C, 0, [c for c in full if c not in cs])
                                res["partial_r2_" + gn] = (r_wo - r_full) / r_wo; res["delta_r2_" + gn] = (r_wo - r_full) / C[:, 0, 0]
                            for k, v in res.items():
                                accR.setdefault((rname, variant, k), []).append(v)
                    print("partial", enc, q, N, d, flush=True)
                for (xname, s), lst in accP.items():
                    pt, lo, hi = ci(np.mean(lst, axis=0)); rows_p.append(dict(enc=enc, q=q, N=N, x=xname, stat=s, point=pt, lo90=lo, hi90=hi))
                for (rname, variant, k), lst in accR.items():
                    pt, lo, hi = ci(np.mean(lst, axis=0)); rows_r.append(dict(enc=enc, q=q, N=N, score=rname, age_term=variant, stat=k, point=pt, lo90=lo, hi90=hi))
    pd.DataFrame(rows_p).to_csv(f"{HERE}/partial_cells.csv", index=False); pd.DataFrame(rows_r).to_csv(f"{HERE}/regression_cells.csv", index=False)


# ------------------------------------------------------------------ (d) stricter R5
def ks_hist(Hs, Hc):
    cs = np.cumsum(Hs, 1) / Hs.sum(1, keepdims=True); cc = np.cumsum(Hc, 1) / Hc.sum(1, keepdims=True)
    return np.abs(cs - cc).max(1)


def set_stats(Ws, Wc, vals, G):
    """Ws, Wc (B, n) entry weights of set and complement per patient; vals dict of (n,) arrays; G (n, U) one-hot of age.  SMD per variable and KS of age."""
    out = {}
    ns, nc = Ws.sum(1), Wc.sum(1)
    for name, v in vals.items():
        ms, mc = (Ws @ v) / ns, (Wc @ v) / nc
        vs, vc = (Ws @ (v * v)) / ns - ms ** 2, (Wc @ (v * v)) / nc - mc ** 2
        out["smd_" + name] = (ms - mc) / np.sqrt((vs + vc) / 2)
    out["ks_age"] = ks_hist(Ws @ G, Wc @ G); out["size"] = ns
    return out


def run_disagree(B):
    te = np.load(f"{L5.WORK}/split.npz")["test"]; M = L.meta_matrix(L.load_meta(), te)
    vals = dict(age=M["age"], sex_f=M["sex_f"], ap=M["ap"], portable=M["portable"])
    ages = np.unique(M["age"]); G = (M["age"][:, None] == ages[None, :]).astype(float)
    W = weights(B, NTEST); rows = []
    for enc in ENCS:
        for q in QS:
            for N in NS:
                s = np.zeros(NTEST)
                for d in range(DRAWS):
                    sc = np.load(f"{L.W8}/scores/F_{enc}_{q}_{N}_{d}.npz"); s += ((sc["dq"] > 0) != (sc["dr"] > 0))
                c = DRAWS - s
                obs = set_stats(W * s[None, :], W * c[None, :], vals, G)
                rs = np.random.RandomState(11); P = np.stack([rs.permutation(s) for _ in range(B)]); nul = set_stats(P, DRAWS - P, vals, G)
                row = dict(enc=enc, q=q, N=N, pooled_size=int(s.sum()), unique_patients=int((s > 0).sum()), size_draw_mean=float(s.sum() / DRAWS))
                for k in obs:
                    if k == "size": continue
                    pt, lo, hi = ci(obs[k]); row[k] = pt; row[k + "_lo90"] = lo; row[k + "_hi90"] = hi
                row["ks_null95"] = float(np.quantile(nul["ks_age"], 0.95)); row["smd_age_null95_abs"] = float(np.quantile(np.abs(nul["smd_age"]), 0.95))
                row["ks_null_median"] = float(np.median(nul["ks_age"]))
                row["age_mean_set"] = float((s @ M["age"]) / s.sum()); row["age_mean_comp"] = float((c @ M["age"]) / c.sum())
                rows.append(row); print("disagree", enc, q, N, row["pooled_size"], round(row["smd_age"], 3), round(row["ks_age"], 3), flush=True)
    pd.DataFrame(rows).to_csv(f"{HERE}/disagree_cells.csv", index=False)


# ------------------------------------------------------------------ (c) references at N = 36,837 against S7 full-embedding quantum
def ref_models():
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler
    sp = lambda: ("a", SplineTransformer(n_knots=5, degree=3, extrapolation="constant"), ["age"])
    return dict(
        age_only=lambda: make_pipeline(ColumnTransformer([sp()]), StandardScaler(), LogisticRegression(C=1.0, max_iter=500)),
        age_sex_view=lambda: make_pipeline(ColumnTransformer([sp(), ("s", "passthrough", ["sex"]), ("c", OneHotEncoder(handle_unknown="ignore"), ["view"])]), StandardScaler(with_mean=False), LogisticRegression(C=1.0, max_iter=500)),
        meta_all=lambda: make_pipeline(ColumnTransformer([sp(), ("s", "passthrough", ["sex", "portable"]), ("c", OneHotEncoder(handle_unknown="ignore"), ["race", "view"])]), StandardScaler(with_mean=False), LogisticRegression(C=1.0, max_iter=500)))


def run_ref(B):
    meta = L.load_meta(); rows_t, rows_c = [], []
    for enc in ENCS:
        X, y, trp, te = L5.load(enc, "ins"); del X
        assert len(trp) == 36837, len(trp)
        fr = lambda r: pd.DataFrame(dict(age=meta["age"][r].astype(float), sex=meta["sex_f"][r].astype(float), race=meta["race"][r], view=meta["view"][r], portable=meta["portable"][r].astype(float)))
        dtr, dte = fr(trp), fr(te); ytr, yte = y[trp], y[te]
        sc = {k: v for k, v in np.load(f"{S7SC}/rich_ins_{enc}_full_full_0.npz").items()}
        s7 = {r["method"]: r["auc"] for r in json.load(open(f"{S7}/parts/rich_ins_{enc}_full_full_0.json"))}
        S = {"quantum_S7": sc["quantum_tuned"], "rbf_S7": sc["rbf_tuned"], "logreg_S7": sc["logreg_d_tuned"]}
        for k, m in (("quantum_S7", "quantum_tuned"), ("rbf_S7", "rbf_tuned"), ("logreg_S7", "logreg_d_tuned")):
            assert abs(L.auc(yte, S[k]) - s7[m]) < 1e-6, (enc, k, L.auc(yte, S[k]), s7[m])
        for name, f in ref_models().items():
            S[name] = f().fit(dtr, ytr).decision_function(dte)
        for k, v in S.items():
            rows_t.append(dict(enc=enc, model=k, n_train=len(trp), n_test=len(te), auc=L.auc(yte, v), source="S7 scores" if k.endswith("_S7") else "metadata only, fit here"))
        a8 = pd.read_csv(f"{PAR}/auc_cells.csv"); a8 = a8[(a8.enc == enc) & (a8.q == 16) & (a8.N == 8000)].iloc[0]
        for k, c in (("quantum_S8_q16_N8000", "auc_quantum"), ("age_only_S8_N8000", "auc_ref_age"), ("meta_all_S8_N8000", "auc_ref_meta_all")):
            rows_t.append(dict(enc=enc, model=k, n_train=8000, n_test=len(te), auc=float(a8[c]), source="S8 draw mean, context only (q = 16)"))
        for a, b in (("quantum_S7", "age_only"), ("quantum_S7", "age_sex_view"), ("quantum_S7", "meta_all"), ("quantum_S7", "rbf_S7"), ("quantum_S7", "logreg_S7"), ("rbf_S7", "age_only"), ("logreg_S7", "age_only")):
            pt, lo, hi, _ = L5.boot_gap(yte, S[a][None], S[b][None], B=B, seed=0)
            rows_c.append(dict(enc=enc, a=a, b=b, auc_a=L.auc(yte, S[a]), auc_b=L.auc(yte, S[b]), gap=pt, lo90=lo, hi90=hi))
        print("ref", enc, flush=True)
    pd.DataFrame(rows_t).to_csv(f"{HERE}/ref_table.csv", index=False); pd.DataFrame(rows_c).to_csv(f"{HERE}/ref_contrasts.csv", index=False)


if __name__ == "__main__":
    B = int(sys.argv[sys.argv.index("--boot") + 1]) if "--boot" in sys.argv else 1000
    {"partial": run_partial, "disagree": run_disagree, "ref": run_ref}[sys.argv[1]](B)
