#!/usr/bin/env python
"""S7 (round 6 weakness follow-ups): resumable worker loop.  See RUNBOOK_S7.md for the design and the fixed readings.

  python s7_run.py worker [arm ...]   claim and run tasks (arms: rich, cov, covcheck, echo); any number of workers, one GPU each
  python s7_run.py list
Per task: tuned quantum kernel (exact MPS kernel, bandwidth factor x C), tuned RBF on the SAME features (gamma factor x C), tuned logistic
regression on the same features; all kernels through the same exact libsvm (SVC, precomputed Gram, class_weight balanced), same inner folds.
Aggregates only go under parts/ (committed); per-row test scores go to ~/orcd/pool/s7_scale/scores (stay on the cluster).
"""
import json, os, subprocess, sys, time, warnings
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, REPO); sys.path.insert(0, HERE)
import s7_lib as L
from qve.process import data_prepare_cv
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from joblib import Parallel, delayed
warnings.filterwarnings("ignore")

PARTS = os.path.join(HERE, "parts"); CLAIMS = os.path.join(L.WORK7, "claims"); SCORES = os.path.join(L.WORK7, "scores")
C_GRID = [0.1, 0.3, 1, 3, 10, 30, 100]
GAMMA_FACTORS = [0.1, 0.3, 1, 3, 10]
KAPPA = float(os.environ.get("S7_KAPPA", "0.75"))                 # small-angle width of the fidelity kernel, fixed from the probe (RUNBOOK_S7.md)
BF_GRID = [float(np.sqrt(g / KAPPA)) for g in GAMMA_FACTORS]      # bandwidth factors giving the same effective gamma grid as the RBF
BETA_GRID_S5 = [0.25, 0.5, 1.0, 2.0]                              # S5 angle scales, used by the Covertype arm (reproduces S5 exactly)
GF_COVWIDE = [0.1, 0.3, 1, 3, 10, 30, 100]; BETA_COVWIDE = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]       # sensitivity arms (RUNBOOK_S7.md amendment)
GF_COVWIDE2 = [3, 10, 30, 100, 300, 1000]; BETA_COVWIDE2 = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]       # second sensitivity step, q = 16 only
GF_RICHWIDE = [0.01, 0.03, 0.1, 0.3, 1, 3, 10]
LR_GRID = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0]
ENCS = ["rad-dino", "medsiglip"]; DS = [64, 128, 256, "full"]; RICH_N = [2000, 8000, 16000, "full"]; RICH_DRAWS = 3
COV_QS = [8, 12, 16, 20]; COV_DRAWS = 20; COV_N = 36837
N_TUNE_MAX = 4000; NTHR = int(os.environ.get("S7_THREADS", "6"))


def tasks():
    out = []
    for N in reversed(RICH_N):
        for enc in ENCS:
            for d in reversed(DS):
                for dr in range(1 if N == "full" else RICH_DRAWS):
                    out.append(("rich", "ins", enc, d, N, dr))
    for q in (8, 16):
        out.append(("covcheck", "covtype_c2", "pub", q, "full", 0))
    for dr in range(COV_DRAWS):
        for q in reversed(COV_QS):
            out.append(("cov", "covtype_c2", "pub", q, COV_N, dr))
    for dr in range(COV_DRAWS):
        for q in (16, 12):
            out.append(("covwide", "covtype_c2", "pub", q, COV_N, dr))
    for dr in range(COV_DRAWS):
        out.append(("covwide2", "covtype_c2", "pub", 16, COV_N, dr))
    for N in ("full", 16000):
        for enc in ENCS:
            for dr in range(1 if N == "full" else RICH_DRAWS):
                out.append(("richwide", "ins", enc, "full", N, dr))
    try:
        import s7_echo
        out += s7_echo.tasks()
    except ImportError:
        pass
    return out


def tid(t):
    return "_".join(str(x) for x in t)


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


def _fit_auc(Ktr, ytr, Kva, yva, C):
    c = SVC(kernel="precomputed", C=C, class_weight="balanced").fit(Ktr, ytr)
    return roc_auc_score(yva, c.decision_function(Kva))


def cv_kernel(K, y, folds, Cs):
    """Mean inner-CV AUC per C (same folds for every method); libsvm fits run in threads (the fit releases the GIL)."""
    sub = [(K[np.ix_(tr, tr)], y[tr], K[np.ix_(va, tr)], y[va]) for tr, va in folds]
    res = Parallel(n_jobs=NTHR, prefer="threads")(delayed(_fit_auc)(*s, C) for s in sub for C in Cs)
    res = np.array(res).reshape(len(folds), len(Cs)).mean(0)
    return {C: float(v) for C, v in zip(Cs, res)}


def fit_kernel(Ktr, ytr, Kte, C):
    t = time.time(); c = SVC(kernel="precomputed", C=C, class_weight="balanced").fit(Ktr, ytr); fs = time.time() - t
    return c.decision_function(Kte), fs, int(c.n_support_.sum())


def load(t):
    arm, lab, enc, d, N, dr = t
    if arm in ("cov", "covcheck", "covwide", "covwide2"):
        p = np.load(f"{L.WORK}/pub_covtype_c2.npz")
        X, y, trp, te = p["X"].astype(np.float64), p["y"], p["train_pool"], p["test"]
        if arm in ("cov", "covwide", "covwide2"):
            rest = np.setdiff1d(np.arange(len(y)), te)          # all rows outside the fixed test set (575,012)
            tr = np.sort(np.random.RandomState(7000 + dr).choice(rest, COV_N, replace=False))
        else:
            tr = trp
        return X, y, tr, te
    if arm in ("rich", "richwide"):
        p = np.load(f"{L.WORK}/pool_{enc}.npz"); s = np.load(f"{L.WORK}/split.npz")
        trp, te = s["train_pool"], s["test"]
        tr = trp if N == "full" else np.random.RandomState(1000 + dr).permutation(trp)[:N]     # same rows as S5 for the same draw
        return p["X"].astype(np.float64), p["y"], tr, te
    import s7_echo
    return s7_echo.load(t)


def run_task(t):
    import torch, gc
    gc.collect(); torch.cuda.empty_cache()
    arm, lab, enc, d, N, dr = t
    X, y, tr, te = load(t)
    Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
    n = len(ytr); Cs = C_GRID; t0 = time.time()
    gfs = {"covwide": GF_COVWIDE, "covwide2": GF_COVWIDE2, "richwide": GF_RICHWIDE}.get(arm, GAMMA_FACTORS)
    if arm in ("cov", "covcheck", "covwide", "covwide2"):
        q = d; dd = q
        Ftr, Fte = data_prepare_cv(q, Xtr, Xte, fix_leakage=True, pi_angles=False)        # S5 pipeline (per-column min-max)
        round8 = True; betas = {"covwide": BETA_COVWIDE, "covwide2": BETA_COVWIDE2}.get(arm, BETA_GRID_S5)
        folds_seed = dr
    else:
        dd = Xtr.shape[1] if d == "full" else d
        Ftr, Fte = L.rich_features(Xtr, Xte, dd)
        round8 = False; bfs = [float(np.sqrt(g / KAPPA)) for g in gfs]; betas = [b * np.sqrt(1.0 / (dd * Ftr.var())) for b in bfs]
        folds_seed = dr
    Ftr, Fte = np.asarray(Ftr, float), np.asarray(Fte, float)
    nt = min(n, N_TUNE_MAX)
    folds = list(StratifiedKFold(3, shuffle=True, random_state=folds_seed).split(Ftr[:nt], ytr[:nt]))
    base = dict(arm=arm, label=lab, encoder=enc, d=(dd if arm not in ("cov", "covcheck", "covwide", "covwide2") else d), q=dd, N=("full" if N == "full" else N), N_train=n, draw=dr,
                N_test=len(yte), pos_train=int(ytr.sum()), n_tune=nt)
    gs = 1.0 / (dd * Ftr.var())
    rows, scores = [], {}
    # ---- tuning on the first nt training rows
    cvq = {}
    for bi, beta in enumerate(betas):
        K = L.mps_gram(Ftr[:nt], Ftr[:nt], beta, unit_diag=True, round8=round8)
        for C, s in cv_kernel(K, ytr[:nt], folds, Cs).items():
            cvq[(bi, C)] = s
    bq = max(cvq, key=lambda k: (cvq[k], -k[0], -Cs.index(k[1])))
    cvr = {}
    for gf in gfs:
        K = L.gpu_rbf(Ftr[:nt], Ftr[:nt], gf * gs)
        for C, s in cv_kernel(K, ytr[:nt], folds, Cs).items():
            cvr[(gf, C)] = s
    br = max(cvr, key=lambda k: (cvr[k], -gfs.index(k[0]), -Cs.index(k[1])))
    t_tune = time.time() - t0
    # ---- final quantum fit at N
    torch.cuda.synchronize(); tk = time.time()
    beta = betas[bq[0]]
    Ktr = L.mps_gram(Ftr, Ftr, beta, unit_diag=True, round8=round8); Kte = L.mps_gram(Fte, Ftr, beta, round8=round8)
    gram_q = time.time() - tk
    dec, fs, nsv = fit_kernel(Ktr, ytr, Kte, bq[1]); del Ktr, Kte
    hq = (f"beta={beta:.5g};C={bq[1]}" if round8 else f"bf={bfs[bq[0]]:.4g};beta={beta:.5g};C={bq[1]}")
    rows.append(dict(method="quantum_tuned", hyper=hq, bw_index=bq[0], bw_edge=int(bq[0] in (0, len(betas) - 1)), cv_auc=cvq[bq], gram_sec=round(gram_q, 1), fit_sec=round(fs, 1), n_sv=nsv, **metrics(yte, dec)))
    scores["quantum_tuned"] = dec
    # ---- final RBF fit at N on the same features
    gam = br[0] * gs
    tk = time.time(); Rtr = L.gpu_rbf(Ftr, Ftr, gam); Rte = L.gpu_rbf(Fte, Ftr, gam); gram_r = time.time() - tk
    dec, fs, nsv = fit_kernel(Rtr, ytr, Rte, br[1]); del Rtr, Rte
    rows.append(dict(method="rbf_tuned", hyper=f"gamma_factor={br[0]};C={br[1]}", bw_index=gfs.index(br[0]), bw_edge=int(br[0] in (gfs[0], gfs[-1])),
                     cv_auc=cvr[br], gram_sec=round(gram_r, 1), fit_sec=round(fs, 1), n_sv=nsv, **metrics(yte, dec)))
    scores["rbf_tuned"] = dec
    # ---- tuned logistic regression on the same features (rich arm only)
    if arm in ("rich", "echo", "richwide"):
        tk = time.time()
        pipe = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=300))
        g = GridSearchCV(pipe, {"logisticregression__C": LR_GRID}, scoring="roc_auc", cv=folds, n_jobs=NTHR, refit=False)
        g.fit(Ftr[:nt], ytr[:nt]); Cb = g.best_params_["logisticregression__C"]
        pipe.set_params(logisticregression__C=Cb).fit(Ftr, ytr); dec = pipe.decision_function(Fte)
        rows.append(dict(method="logreg_d_tuned", hyper=f"C={Cb}", cv_auc=float(g.best_score_), fit_sec=round(time.time() - tk, 1), n_sv=0, **metrics(yte, dec)))
        scores["logreg_d_tuned"] = dec
    os.makedirs(SCORES, exist_ok=True)
    np.savez(f"{SCORES}/{tid(t)}.npz", **scores)
    for r in rows:
        r.update(base); r["tune_sec"] = round(t_tune, 1)
    json.dump(rows, open(f"{PARTS}/{tid(t)}.json", "w"))
    gc.collect(); torch.cuda.empty_cache()
    print(f"done {tid(t)} in {time.time()-t0:.0f}s: " + " ".join(f"{r['method']}={r['auc']:.4f}" for r in rows), flush=True)


def worker(arms):
    import torch
    print(f"worker job={os.environ.get('SLURM_JOB_ID')} gpu={torch.cuda.get_device_name(0)} threads={NTHR} arms={arms}", flush=True)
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
    else:
        worker(sys.argv[2:])
