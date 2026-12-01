#!/usr/bin/env python
"""S9 (round 7, closing the review gaps of S7): pilots for the grid-extension rule, then resumable worker loops.  Design and fixed readings: RUNBOOK_S9.md.

  python s9_run.py pilot cov|echo|fair     grid-extension pilot (inner-CV AUC only, no final fit, no test scoring); writes pilot_<dom>.json and merges grids.json
  python s9_run.py worker [arm ...]        arms: cov, covtune, echo, fair, lr (production; need grids.json)
  python s9_run.py list
Copy of the S7 worker logic with: frozen interior grids from grids.json, patient-grouped inner folds and tuning on all rows for the echo cohort, tuning at the
full N for the full-embedding tasks, a wide logistic regression grid, per-bandwidth CV cache (resumable).  Aggregates under parts/ (committed); per-row scores and
caches under ~/orcd/pool/s9_scale (cluster only).
"""
import json, os, subprocess, sys, time, warnings
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, REPO); sys.path.insert(0, HERE)
import s9_lib as L
from qve.process import data_prepare_cv
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score
from sklearn.model_selection import StratifiedKFold, GroupKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from joblib import Parallel, delayed
warnings.filterwarnings("ignore")

PARTS = os.path.join(HERE, "parts"); GRIDS = os.path.join(HERE, "grids.json")
CLAIMS = os.path.join(L.WORK9, "claims"); SCORES = os.path.join(L.WORK9, "scores"); CACHE = os.path.join(L.WORK9, "cache")
KAPPA = 0.75
C_LADDER = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000]
LR_C = [float(10 ** (k / 2)) for k in range(-10, 5)]                 # 1e-5 ... 1e2, 15 values
COV_QS = [8, 12, 16, 20]; COV_DRAWS = 20; COV_N = 36837; N_TUNE_COV = 4000; N_TUNE_COVTUNE = 12000
ECHO_MODELS = ["vjepa2-vitl", "vjepa2.1-vitl-mimic-pt-100"]; ECHO_LABELS = ["ins", "gender"]; ECHO_DS = [128, "full"]; ECHO_NS = [1000, 2000, 4000, "full"]
ENCS = ["rad-dino", "medsiglip"]
NTHR = int(os.environ.get("S9_THREADS", "6"))
EDGE_RATE = 0.10; MAX_ROUNDS = 6
START = {
    "cov": dict(mode="beta", q_bw=[0.25, 0.5, 1.0, 2.0], r_bw=[0.1, 0.3, 1.0, 3.0, 10.0], C_q=[0.1, 0.3, 1, 3, 10, 30, 100], C_r=[0.1, 0.3, 1, 3, 10, 30, 100]),
    "echo": dict(mode="gf", q_bw=[0.1, 0.3, 1.0, 3.0, 10.0], r_bw=[0.1, 0.3, 1.0, 3.0, 10.0], C_q=[0.1, 0.3, 1, 3, 10, 30, 100], C_r=[0.1, 0.3, 1, 3, 10, 30, 100]),
    "fair": dict(mode="gf", q_bw=[1 / 256, 1 / 64, 1 / 16, 1 / 4, 1.0, 4.0, 16.0], r_bw=[1 / 256, 1 / 64, 1 / 16, 1 / 4, 1.0, 4.0, 16.0],
                 C_q=[0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000], C_r=[0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000]),
}
STEP = {("cov", "q"): 2.0, ("cov", "r"): 4.0, ("echo", "q"): 4.0, ("echo", "r"): 4.0, ("fair", "q"): 4.0, ("fair", "r"): 4.0}
DOM = {"lr": "fair", "cov": "cov", "covtune": "cov", "covpilot": "cov", "echo": "echo", "echopilot": "echo", "fair": "fair", "fairpilot": "fair"}


def rd(v):
    return float(f"{v:.10g}")


def tid(t):
    return "_".join(str(x) for x in t)


def grids():
    return json.load(open(GRIDS))


# ------------------------------------------------------------------ tasks
def tasks():
    out = []
    for dr in range(COV_DRAWS):
        for q in reversed(COV_QS):
            out.append(("cov", "covtype_c2", "pub", q, COV_N, dr))
    for N in reversed(ECHO_NS):
        for lab in ECHO_LABELS:
            for m in ECHO_MODELS:
                for d in reversed(ECHO_DS):
                    for dr in range(1 if N == "full" else 3):
                        out.append(("echo", lab, m, d, N, dr))
    for enc in ENCS:
        out.append(("fair", "ins", enc, "full", "full", 0))
    for enc in ENCS:
        out.append(("lr", "ins", enc, "full", "full", 0))
    for dr in range(5):
        out.append(("covtune", "covtype_c2", "pub", 16, COV_N, dr))
    return out


def pilot_tasks(dom):
    if dom == "cov":
        return [("covpilot", "covtype_c2", "pub", q, COV_N, k) for k in range(3) for q in COV_QS]
    if dom == "echo":
        return [("echopilot", lab, m, d, N, dr) for lab in ECHO_LABELS for m in ECHO_MODELS for d in ECHO_DS for N, dr in [("full", 0), (4000, 0), (4000, 1), (4000, 2)]]
    return [("fairpilot", "ins", enc, "full", 16000, 0) for enc in ENCS]


# ------------------------------------------------------------------ data
def echo_split(subject, y):
    pats, first = np.unique(subject, return_index=True)
    py = y[first]; rs = np.random.RandomState(2026); te_p = []
    for c in (0, 1):
        pc = pats[py == c]; te_p += list(rs.choice(pc, int(round(0.2 * len(pc))), replace=False))
    te = np.where(np.isin(subject, te_p))[0]
    return np.setdiff1d(np.arange(len(y)), te), te


def load(t):
    """X, y, train rows, test rows, subject ids (echo only)."""
    arm, lab, enc, d, N, dr = t
    if arm in ("cov", "covtune", "covpilot"):
        p = np.load(f"{L.WORK}/pub_covtype_c2.npz")
        X, y, te = p["X"].astype(np.float64), p["y"], p["test"]
        rest = np.setdiff1d(np.arange(len(y)), te)
        seed = 9100 + dr if arm == "covpilot" else 7000 + dr
        return X, y, np.sort(np.random.RandomState(seed).choice(rest, COV_N, replace=False)), te, None
    if arm in ("fair", "fairpilot", "lr"):
        p = np.load(f"{L.WORK}/pool_{enc}.npz"); s = np.load(f"{L.WORK}/split.npz")
        trp, te = s["train_pool"], s["test"]
        tr = trp if N == "full" else np.random.RandomState(1000 + dr).permutation(trp)[:N]
        return p["X"].astype(np.float64), p["y"], tr, te, None
    p = np.load(f"{L.ECHO}/echo_{enc}.npz")
    y = p[lab]; trp, te = echo_split(p["subject"], p["ins"] if lab == "ins" else p["gender"])
    tr = trp if N == "full" else np.random.RandomState(1000 + dr).permutation(trp)[:N]
    return p["X"].astype(np.float64), y, tr, te, p["subject"]


class Prep:
    """Features, folds, bandwidth scale for one task.  For pilots the test rows are replaced by 5 training rows (never used)."""
    def __init__(self, t, pilot=False):
        arm, lab, enc, d, N, dr = t
        self.t = t; self.dom = DOM[arm]
        X, y, tr, te, sub = load(t)
        Xtr, self.ytr = X[tr], y[tr]
        Xte = Xtr[:5] if pilot else X[te]; self.yte = None if pilot else y[te]
        self.subject_te = None if (pilot or sub is None) else sub[te]
        n = len(self.ytr)
        if self.dom == "cov":
            q = d; self.dd = q; self.round8 = True
            Ftr, Fte = data_prepare_cv(q, Xtr, Xte, fix_leakage=True, pi_angles=False)
            self.nt = min(n, N_TUNE_COVTUNE if arm == "covtune" else N_TUNE_COV)
            fseed = 100 + dr if arm == "covpilot" else dr
            self.folds = list(StratifiedKFold(3, shuffle=True, random_state=fseed).split(Ftr[:self.nt], self.ytr[:self.nt]))
        else:
            self.dd = Xtr.shape[1] if d == "full" else d; self.round8 = False
            Ftr, Fte = L.rich_features(Xtr, Xte, self.dd)
            self.nt = n
            if self.dom == "echo":
                s = sub[tr]; u, inv = np.unique(s, return_inverse=True); g = np.random.RandomState(dr).permutation(len(u))[inv]
                self.folds = list(GroupKFold(3).split(Ftr, self.ytr, g))
                for a, b in self.folds:
                    assert len(set(s[a]) & set(s[b])) == 0 and 0 < self.ytr[b].sum() < len(b)
            else:
                self.folds = list(StratifiedKFold(3, shuffle=True, random_state=0).split(Ftr, self.ytr))
        self.Ftr, self.Fte = np.asarray(Ftr, float), np.asarray(Fte, float)
        self.gs = 1.0 / (self.dd * self.Ftr.var()); self.n = n

    def beta(self, bw, mode):
        return float(bw) if mode == "beta" else float(np.sqrt(bw / KAPPA) * np.sqrt(self.gs))

    def gram_q(self, bw, mode, Fa, Fb, unit_diag):
        return L.mps_gram(Fa, Fb, self.beta(bw, mode), unit_diag=unit_diag, round8=self.round8)


# ------------------------------------------------------------------ tuning with a per-bandwidth cache
def _fit_auc(Ktr, ytr, Kva, yva, C):
    c = SVC(kernel="precomputed", C=C, class_weight="balanced").fit(Ktr, ytr)
    return roc_auc_score(yva, c.decision_function(Kva))


def cv_kernel(K, y, folds, Cs, nthr):
    out = np.zeros((len(folds), len(Cs)))
    for fi, (tr, va) in enumerate(folds):
        Ktr = K[np.ix_(tr, tr)]; Kva = K[np.ix_(va, tr)]
        out[fi] = Parallel(n_jobs=nthr, prefer="threads")(delayed(_fit_auc)(Ktr, y[tr], Kva, y[va], C) for C in Cs)
        del Ktr, Kva
    return {C: float(v) for C, v in zip(Cs, out.mean(0))}


def ckey(model, bw, C):
    return f"{model}|{rd(bw)}|{C}"


class Tuner:
    def __init__(self, P, mode, cachefile=None):
        self.P, self.mode, self.cf = P, mode, cachefile
        self.cache = json.load(open(cachefile)) if cachefile and os.path.exists(cachefile) else {}
        self.nthr = 3 if (P.dom == "fair") else NTHR

    def score(self, model, bw, Cs):
        need = [C for C in Cs if ckey(model, bw, C) not in self.cache]
        if need:
            P = self.P; Ft = P.Ftr[:P.nt]
            K = P.gram_q(bw, self.mode, Ft, Ft, True) if model == "q" else L.gpu_rbf(Ft, Ft, bw * P.gs)
            for C, s in cv_kernel(K, P.ytr[:P.nt], P.folds, need, self.nthr).items():
                self.cache[ckey(model, bw, C)] = s
            del K
            if self.cf:
                os.makedirs(os.path.dirname(self.cf), exist_ok=True); json.dump(self.cache, open(self.cf + ".tmp", "w")); os.replace(self.cf + ".tmp", self.cf)
        return {C: self.cache[ckey(model, bw, C)] for C in Cs}

    def best(self, model, bws, Cs):
        for bw in bws:
            self.score(model, bw, Cs)
        k = max(((i, C) for i in range(len(bws)) for C in Cs), key=lambda k: (self.cache[ckey(model, bws[k[0]], k[1])], -k[0], -Cs.index(k[1])))
        return k, self.cache[ckey(model, bws[k[0]], k[1])]


# ------------------------------------------------------------------ pilot: grid-extension rule
def extend(vals, step, sides, n=2):
    v = list(vals)
    if "lo" in sides:
        v = [rd(vals[0] / step ** k) for k in range(n, 0, -1)] + v
    if "hi" in sides:
        v = v + [rd(vals[-1] * step ** k) for k in range(1, n + 1)]
    return v


def extend_C(Cs, sides, n=2):
    i0, i1 = C_LADDER.index(Cs[0]), C_LADDER.index(Cs[-1]); v = list(Cs)
    if "lo" in sides:
        v = C_LADDER[max(0, i0 - n):i0] + v
    if "hi" in sides:
        v = v + C_LADDER[i1 + 1:i1 + 1 + n]
    return v


def pilot(dom):
    g = {k: (list(v) if isinstance(v, list) else v) for k, v in START[dom].items()}
    T = pilot_tasks(dom); preps = {}; tuners = {}
    log = []
    for rnd in range(MAX_ROUNDS + 1):
        picks = {"q": [], "r": []}
        for t in T:
            if t not in preps:
                preps[t] = Prep(t, pilot=True); tuners[t] = Tuner(preps[t], g["mode"], f"{CACHE}/pilot_{tid(t)}.json")
            for m in ("q", "r"):
                (ib, C), cv = tuners[t].best(m, g[m + "_bw"], g["C_" + m])
                picks[m].append(dict(task=tid(t), bw_index=ib, bw=g[m + "_bw"][ib], C=C, cv_auc=cv, bw_edge=int(ib in (0, len(g[m + "_bw"]) - 1)), C_edge=int(C in (g["C_" + m][0], g["C_" + m][-1]))))
        rec = dict(round=rnd, grid={k: v for k, v in g.items()}, picks=picks, rates={}, hits={})
        grow = False
        for m in ("q", "r"):
            P = picks[m]; nb, nc = len(g[m + "_bw"]), len(g["C_" + m])
            lo_b = sum(1 for p in P if p["bw_index"] == 0); hi_b = sum(1 for p in P if p["bw_index"] == nb - 1)
            lo_c = sum(1 for p in P if p["C"] == g["C_" + m][0]); hi_c = sum(1 for p in P if p["C"] == g["C_" + m][-1])
            rb = (lo_b + hi_b) / len(P); rc = (lo_c + hi_c) / len(P)
            rec["rates"][m] = dict(bandwidth=rb, C=rc); rec["hits"][m] = dict(bw_lo=lo_b, bw_hi=hi_b, C_lo=lo_c, C_hi=hi_c)
            if rnd < MAX_ROUNDS:
                if rb >= EDGE_RATE:
                    sides = [s for s, c in (("lo", lo_b), ("hi", hi_b)) if c > 0]; g[m + "_bw"] = extend(g[m + "_bw"], STEP[(dom, m)], sides); grow = True
                if rc >= EDGE_RATE:
                    sides = [s for s, c in (("lo", lo_c), ("hi", hi_c)) if c > 0]
                    new = extend_C(g["C_" + m], sides)
                    if new != g["C_" + m]:
                        g["C_" + m] = new; grow = True
        log.append(rec)
        print(f"pilot {dom} round {rnd}: rates {rec['rates']} hits {rec['hits']}", flush=True)
        if not grow:
            break
    final = dict(g); final["rounds_used"] = len(log); final["final_rates"] = log[-1]["rates"]
    json.dump(dict(domain=dom, rule=f"edge-hit rate >= {EDGE_RATE} extends by 2 ladder points per hit side, max {MAX_ROUNDS} rounds", log=log, final=final), open(f"{HERE}/pilot_{dom}.json", "w"), indent=1)
    G = json.load(open(GRIDS)) if os.path.exists(GRIDS) else {}
    G[dom] = final; json.dump(G, open(GRIDS, "w"), indent=1)
    print("final grid", dom, final, flush=True)


# ------------------------------------------------------------------ production
def claim(t):
    os.makedirs(CLAIMS, exist_ok=True); os.makedirs(PARTS, exist_ok=True)
    if os.path.exists(f"{PARTS}/{tid(t)}.json"):
        return False
    p = f"{CLAIMS}/{tid(t)}"
    if os.path.exists(p + ".failed"):
        return False
    me = os.environ.get("SLURM_JOB_ID", "0")
    try:
        fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, me.encode()); os.close(fd); return True
    except FileExistsError:
        try:
            owner = open(p).read().strip()
        except Exception:
            return False
        alive = owner != "0" and subprocess.run(["squeue", "-h", "-j", owner], capture_output=True, text=True).stdout.strip() != ""
        if owner == me or not alive:
            open(p, "w").write(me); return True
        return False


def metrics(y, dec):
    pred = (dec > 0).astype(int)
    return dict(auc=float(roc_auc_score(y, dec)), f1=float(f1_score(y, pred, zero_division=0)), acc=float(accuracy_score(y, pred)), n_pred_pos=int(pred.sum()))


def fit_kernel(Ktr, ytr, Kte, C):
    t = time.time(); c = SVC(kernel="precomputed", C=C, class_weight="balanced").fit(Ktr, ytr); fs = time.time() - t
    return c.decision_function(Kte), fs, int(c.n_support_.sum())


def lr_tuned(Ftr, ytr, Fte, folds, cw, nthr):
    pipe = make_pipeline(StandardScaler(), LogisticRegression(class_weight=cw, max_iter=2000))
    g = GridSearchCV(pipe, {"logisticregression__C": LR_C}, scoring="roc_auc", cv=folds, n_jobs=nthr, refit=False)
    g.fit(Ftr, ytr); Cb = g.best_params_["logisticregression__C"]
    pipe.set_params(logisticregression__C=Cb).fit(Ftr, ytr)
    return pipe.decision_function(Fte), Cb, float(g.best_score_), int(Cb in (LR_C[0], LR_C[-1]))


def run_task(t):
    import torch, gc
    gc.collect(); torch.cuda.empty_cache()
    arm, lab, enc, d, N, dr = t; dom = DOM[arm]; t0 = time.time()
    P = Prep(t); n = P.n
    base = dict(arm=arm, label=lab, encoder=enc, d=(d if dom == "cov" else P.dd), q=P.dd, N=N, N_train=n, draw=dr, N_test=len(P.yte), pos_train=int(P.ytr.sum()), n_tune=P.nt)
    rows, scores = [], {}
    if arm == "lr":
        tk = time.time()
        for name, cw in (("lr_unweighted", None), ("lr_balanced", "balanced")):
            dec, Cb, cv, edge = lr_tuned(P.Ftr, P.ytr, P.Fte, P.folds, cw, NTHR)
            rows.append(dict(method=name, hyper=f"C={Cb:.3g}", cv_auc=cv, bw_edge=edge, bw_index=-1, fit_sec=round(time.time() - tk, 1), n_sv=0, **metrics(P.yte, dec))); scores[name] = dec
    else:
        G = grids()[dom]; mode = G["mode"]; qb, rb, Cq, Cr = G["q_bw"], G["r_bw"], G["C_q"], G["C_r"]
        tu = Tuner(P, mode, f"{CACHE}/{tid(t)}.json")
        (iq, Cqb), cvq = tu.best("q", qb, Cq); (ir, Crb), cvr = tu.best("r", rb, Cr); t_tune = time.time() - t0
        beta = P.beta(qb[iq], mode); torch.cuda.synchronize(); tk = time.time()
        Ktr = P.gram_q(qb[iq], mode, P.Ftr, P.Ftr, True); Kte = P.gram_q(qb[iq], mode, P.Fte, P.Ftr, False); gram_q = time.time() - tk
        dec, fs, nsv = fit_kernel(Ktr, P.ytr, Kte, Cqb); del Ktr, Kte
        rows.append(dict(method="quantum_tuned", hyper=f"bw={qb[iq]};beta={beta:.5g};C={Cqb}", bw_index=iq, bw_edge=int(iq in (0, len(qb) - 1)), C_edge=int(Cqb in (Cq[0], Cq[-1])), cv_auc=cvq,
                         gram_sec=round(gram_q, 1), fit_sec=round(fs, 1), n_sv=nsv, **metrics(P.yte, dec))); scores["quantum_tuned"] = dec
        tk = time.time(); Rtr = L.gpu_rbf(P.Ftr, P.Ftr, rb[ir] * P.gs); Rte = L.gpu_rbf(P.Fte, P.Ftr, rb[ir] * P.gs); gram_r = time.time() - tk
        dec, fs, nsv = fit_kernel(Rtr, P.ytr, Rte, Crb); del Rtr, Rte
        rows.append(dict(method="rbf_tuned", hyper=f"gamma_factor={rb[ir]};C={Crb}", bw_index=ir, bw_edge=int(ir in (0, len(rb) - 1)), C_edge=int(Crb in (Cr[0], Cr[-1])), cv_auc=cvr,
                         gram_sec=round(gram_r, 1), fit_sec=round(fs, 1), n_sv=nsv, **metrics(P.yte, dec))); scores["rbf_tuned"] = dec
        if arm == "echo":
            tk = time.time(); dec, Cb, cv, edge = lr_tuned(P.Ftr, P.ytr, P.Fte, P.folds, "balanced", NTHR)
            rows.append(dict(method="logreg_d_tuned", hyper=f"C={Cb:.3g}", cv_auc=cv, bw_edge=edge, bw_index=-1, fit_sec=round(time.time() - tk, 1), n_sv=0, **metrics(P.yte, dec))); scores["logreg_d_tuned"] = dec
        base["tune_sec"] = round(t_tune, 1)
    os.makedirs(SCORES, exist_ok=True); np.savez(f"{SCORES}/{tid(t)}.npz", **scores)
    for r in rows:
        r.update(base)
    json.dump(rows, open(f"{PARTS}/{tid(t)}.json", "w"))
    gc.collect(); torch.cuda.empty_cache()
    print(f"done {tid(t)} in {time.time()-t0:.0f}s: " + " ".join(f"{r['method']}={r['auc']:.4f}" for r in rows), flush=True)


def worker(arms):
    import torch
    print(f"worker job={os.environ.get('SLURM_JOB_ID')} gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else None} threads={NTHR} arms={arms}", flush=True)
    while True:
        did = False
        for t in tasks():
            if arms and t[0] not in arms:
                continue
            if claim(t):
                try:
                    try:
                        run_task(t)
                    except RuntimeError as e:
                        if "out of memory" not in str(e): raise
                        import gc; gc.collect(); torch.cuda.empty_cache(); run_task(t)
                except Exception as e:
                    print(f"FAILED {tid(t)}: {type(e).__name__} {str(e)[:200]}", flush=True)
                    open(f"{CLAIMS}/{tid(t)}.failed", "w").write(f"{type(e).__name__} {str(e)[:300]}")
                    torch.cuda.empty_cache()
                did = True
                break
        if not did:
            print("no claimable task left", flush=True); return


if __name__ == "__main__":
    if sys.argv[1] == "list":
        T = tasks(); print(len(T), "tasks;", {a: sum(1 for t in T if t[0] == a) for a in sorted({t[0] for t in T})})
    elif sys.argv[1] == "pilot":
        pilot(sys.argv[2])
    else:
        worker(sys.argv[2:])
